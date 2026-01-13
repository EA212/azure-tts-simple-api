import os  # 新增：导入os模块用于读取环境变量
import time
import logging
import asyncio
import xml.etree.ElementTree as ET
from typing import Dict, Optional, Tuple, AsyncGenerator
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from datetime import datetime
import azure.cognitiveservices.speech as speechsdk
from concurrent.futures import ThreadPoolExecutor

# 配置日志（增加调试日志级别）
logging.basicConfig(
    level=logging.DEBUG,  # 改为DEBUG级别以显示更多调试信息
    format="%(asctime)s.%(msecs)03d - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("azure_tts_server")

# 保留原有配置（修改voice为可通过环境变量配置）
CONFIG = {
    "api_type": "azure",
    "api_key": "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
    "region": "eastus",
    "text": "Սա օրինակ տեքստ",
    # 修改：优先从环境变量获取默认音色，无则使用原默认值
    "voice": os.getenv("AZURE_DEFAULT_VOICE", "hy-AM-AnahitNeural"),
    "output_format": "raw-24khz-16bit-mono-pcm",
    "retry_count": 3,
    "retry_interval": 1
}

# IndexTTS目标格式（保持不变）
TARGET_FORMAT = {
    "sample_rate": 24000,
    "channels": 1,
    "sample_width": 2,
    "bitrate": 24000 * 1 * 2 * 8
}

# 初始化FastAPI应用（保持不变）
app = FastAPI(title="Azure TTS兼容IndexTTS接口 - 直接PCM输出")

# 数据模型（保持不变）
class TTSRequest(BaseModel):
    text: str
    character: str  # 仍通过该字段接收请求中的音色指定

# 处理耗时统计器（保持不变）
class ProcessingTimer:
    """处理耗时统计器"""
    def __init__(self, stage_name: str):
        self.stage_name = stage_name
        self.start_time = time.time()
        logger.info(f"[{self.stage_name}] 开始处理")
    
    def end(self) -> float:
        elapsed = time.time() - self.start_time
        logger.info(f"[{self.stage_name}] 处理完成 - 耗时: {elapsed:.3f}秒")
        return elapsed

# 初始化Speech SDK配置（逻辑不变，使用修改后的CONFIG["voice"]）
def init_speech_config(voice: str = None) -> speechsdk.SpeechConfig:
    """初始化Speech SDK配置（遵循仓库示例）"""
    try:
        speech_config = speechsdk.SpeechConfig(
            subscription=CONFIG["api_key"],
            region=CONFIG["region"]
        )
        # 设置输出格式（对应 raw-24khz-16bit-mono-pcm）
        speech_config.set_speech_synthesis_output_format(
            speechsdk.SpeechSynthesisOutputFormat.Raw24Khz16BitMonoPcm
        )
        # 使用请求指定的音色或默认音色（默认音色已改为可通过环境变量配置）
        speech_config.speech_synthesis_voice_name = voice or CONFIG["voice"]
        return speech_config
    except Exception as e:
        logger.error(f"初始化Speech配置失败: {str(e)}")
        raise

# 生成符合XML规范的SSML（按仓库示例优化）
def generate_ssml(text: str, voice: str) -> str:
    """使用XML库生成规范的SSML（避免格式错误）"""
    timer = ProcessingTimer("SSML生成")
    
    logger.info(f"输入文本: {text[:100]}... (总长度: {len(text)}字符)")
    logger.info(f"使用音色: {voice}")
    
    # 注册命名空间，确保XML格式正确
    ns = "http://www.w3.org/2001/10/synthesis"
    ET.register_namespace("", ns)
    
    # 构建SSML结构（自动转义特殊字符）
    speak = ET.Element("speak", {
        "version": "1.0",
        "xml:lang": "hy-AM" if voice.startswith("hy-") else "zh-CN"
    })
    voice_elem = ET.SubElement(speak, "voice", {"name": voice})
    voice_elem.text = text
    
    # 格式化XML输出
    ssml = ET.tostring(speak, encoding="unicode", short_empty_elements=False)
    timer.end()
    return ssml

# 异步调用TTS API（保持不变）
async def call_tts_api_async(ssml: str, voice: str, request_id: str) -> Tuple[Optional[speechsdk.SpeechSynthesisResult], Optional[str]]:
    """异步调用TTS API，避免阻塞事件循环"""
    timer = ProcessingTimer(f"TTS API调用 [{request_id}]")
    
    def sync_tts_call():
        """同步TTS调用，在线程池中执行"""
        speech_config = init_speech_config(voice)
        synthesizer = speechsdk.SpeechSynthesizer(
            speech_config=speech_config,
            audio_config=None
        )
        
        retry = 0
        last_error = None
        
        while retry < CONFIG["retry_count"]:
            try:
                logger.info(f"[{request_id}] API调用尝试 - 第 {retry + 1}/{CONFIG['retry_count']} 次")
                
                attempt_start = time.time()
                # 异步调用并获取结果
                result_future = synthesizer.speak_ssml_async(ssml)
                result = result_future.get()
                attempt_time = time.time() - attempt_start
                
                # 处理返回结果
                if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
                    logger.info(f"[{request_id}] API调用成功 - 耗时: {attempt_time:.3f}秒")
                    return result, None
                else:
                    # 解析取消详情
                    cancellation_details = result.cancellation_details
                    error_msg = f"合成取消: {cancellation_details.reason}"
                    if cancellation_details.reason == speechsdk.CancellationReason.Error:
                        error_msg += f", 错误详情: {cancellation_details.error_details}"
                    logger.error(f"[{request_id}] {error_msg}")
                    last_error = error_msg
                    
            except Exception as e:
                error_msg = f"API调用异常: {str(e)}"
                logger.error(f"[{request_id}] {error_msg}")
                last_error = error_msg
                
            retry += 1
            if retry < CONFIG["retry_count"]:
                logger.info(f"[{request_id}] 等待 {CONFIG['retry_interval']}秒后重试...")
                time.sleep(CONFIG["retry_interval"])
        
        logger.error(f"[{request_id}] 所有调用尝试均失败")
        return None, last_error
    
    # 在线程池中执行同步TTS调用
    loop = asyncio.get_event_loop()
    try:
        # 使用线程池执行阻塞操作
        with ThreadPoolExecutor() as pool:
            result = await loop.run_in_executor(pool, sync_tts_call)
        timer.end()
        return result
    except Exception as e:
        timer.end()
        logger.error(f"[{request_id}] 异步调用异常: {str(e)}")
        return None, str(e)

# 修改流式输出函数（保持不变）
async def stream_pcm_with_sdk(result: speechsdk.SpeechSynthesisResult, request_id: str) -> AsyncGenerator[bytes, None]:
    """使用SDK的音频数据实现流式输出"""
    timer = ProcessingTimer(f"流式输出 [{request_id}]")
    
    # 直接使用结果中的音频数据
    pcm_data = result.audio_data
    buffer_size = 32000  # 保持32KB缓冲区
    total_sent_bytes = 0
    stream_start = time.time()
    
    logger.info(f"[{request_id}] 开始流式输出 - 缓冲区大小: {buffer_size}字节, 总数据量: {len(pcm_data)/1024:.1f}KB")
    
    # 分片发送PCM数据
    for i in range(0, len(pcm_data), buffer_size):
        chunk = pcm_data[i:i+buffer_size]
        yield chunk
        total_sent_bytes += len(chunk)
        
        # 进度日志
        if total_sent_bytes % (buffer_size * 4) == 0:
            progress_time = time.time() - stream_start
            speed = total_sent_bytes / progress_time / 1024 if progress_time > 0 else 0
            logger.info(f"[{request_id}] 流式进度 - 已发送: {total_sent_bytes/1024:.1f}KB, 速度: {speed:.1f}KB/s")
        
        # 控制流速度
        await asyncio.sleep(0.005)
    
    # 计算音频时长
    duration_seconds = total_sent_bytes / (TARGET_FORMAT["sample_rate"] * TARGET_FORMAT["channels"] * TARGET_FORMAT["sample_width"])
    logger.info(f"[{request_id}] 流式输出完成 - 总字节: {total_sent_bytes}字节, 时长: {duration_seconds:.3f}秒")
    timer.end()

# 验证PCM数据（保持原有功能）
def validate_pcm_data(pcm_data: bytes) -> Dict:
    """验证PCM数据格式"""
    sample_size = TARGET_FORMAT["sample_width"]
    bytes_per_second = TARGET_FORMAT["sample_rate"] * TARGET_FORMAT["channels"] * TARGET_FORMAT["sample_width"]
    
    duration_seconds = len(pcm_data) / bytes_per_second
    total_samples = len(pcm_data) // sample_size
    
    validation_info = {
        "data_size": len(pcm_data),
        "duration_seconds": duration_seconds,
        "total_samples": total_samples,
        "sample_size": sample_size,
        "is_valid": len(pcm_data) % sample_size == 0,
        "bytes_per_second": bytes_per_second
    }
    
    return validation_info

# 核心TTS接口（增加JSON请求展示）
@app.post("/tts", response_class=StreamingResponse)
async def tts_endpoint(request: TTSRequest, client_request: Request):
    """TTS接口: 接收文本和音色，直接返回PCM流"""
    request_id = f"REQ-{datetime.now().strftime('%Y%m%d%H%M%S%f')[:-3]}"
    client_ip = client_request.client.host if client_request.client else "未知"
    
    logger.info("=" * 60)
    logger.info(f"收到TTS请求 - ID: {request_id}, 客户端IP: {client_ip}")
    
    # 新增：展示原始JSON请求数据
    try:
        # 获取原始请求体
        raw_body = await client_request.body()
        logger.debug(f"[{request_id}] 原始请求JSON: {raw_body.decode('utf-8')}")
        
        # 展示解析后的请求参数
        logger.debug(f"[{request_id}] 解析后的请求参数:")
        logger.debug(f"[{request_id}]   text: {request.text[:100]}... (总长度: {len(request.text)}字符)")
        logger.debug(f"[{request_id}]   character: {request.character}")
    except Exception as e:
        logger.warning(f"[{request_id}] 读取请求数据失败: {str(e)}")
    
    logger.info("=" * 60)
    
    total_timer = ProcessingTimer(f"总请求处理 [{request_id}]")
    stage_times = {}
    
    try:
        # 1. 生成SSML（快速操作，保持同步）
        ssml_timer = ProcessingTimer(f"SSML生成阶段 [{request_id}]")
        ssml = generate_ssml(request.text, request.character)  # 使用请求中的character作为音色
        stage_times["ssml"] = ssml_timer.end()
        
        # 2. 异步调用TTS API（不阻塞事件循环）
        api_timer = ProcessingTimer(f"API调用阶段 [{request_id}]")
        tts_result, error = await call_tts_api_async(ssml, request.character, request_id)
        stage_times["api"] = api_timer.end()
        
        if error or not tts_result:
            raise HTTPException(status_code=500, detail=f"API调用失败: {error}")
        
        # 3. 验证数据（快速操作，保持同步）
        validation_timer = ProcessingTimer(f"数据验证阶段 [{request_id}]")
        pcm_data = tts_result.audio_data
        validation_info = validate_pcm_data(pcm_data)
        stage_times["validation"] = validation_timer.end()
        
        logger.info(f"[{request_id}] 数据验证结果 - 时长: {validation_info['duration_seconds']:.3f}秒, "
                   f"样本数: {validation_info['total_samples']}, 完整性: {'✅' if validation_info['is_valid'] else '⚠️'}")
        
        # 4. 准备流式响应（异步生成器）
        stream_timer = ProcessingTimer(f"流式准备阶段 [{request_id}]")
        response = StreamingResponse(
            stream_pcm_with_sdk(tts_result, request_id),
            media_type="application/octet-stream"
        )
        
        # 保留原有响应头，增加调试相关头信息
        response.headers.update({
            "X-Request-ID": request_id,
            "X-Total-Bytes": str(len(pcm_data)),
            "X-Sample-Rate": str(TARGET_FORMAT["sample_rate"]),
            "X-Channels": str(TARGET_FORMAT["channels"]),
            "X-Sample-Width": str(TARGET_FORMAT["sample_width"]),
            "X-Duration-Seconds": f"{validation_info['duration_seconds']:.3f}",
            "X-Debug-Mode": "true"  # 标识当前为调试模式
        })
        
        stage_times["stream_prepare"] = stream_timer.end()
        
        # 总耗时统计
        total_time = total_timer.end()
        stage_times["total"] = total_time
        
        logger.info(f"[{request_id}] 处理耗时分析:")
        for stage, stage_time in stage_times.items():
            if stage != "total":
                percentage = (stage_time / total_time) * 100
                logger.info(f"[{request_id}]   {stage:15} : {stage_time:6.3f}秒 ({percentage:5.1f}%)")
        logger.info(f"[{request_id}]   {'总计':15} : {total_time:6.3f}秒 (100.0%)")
        
        logger.info(f"[{request_id}] 请求处理完成")
        logger.info("=" * 60)
        
        return response
        
    except HTTPException:
        total_timer.end()
        raise
    except Exception as e:
        total_time = total_timer.end()
        logger.error(f"[{request_id}] 请求处理异常: {str(e)}")
        raise HTTPException(status_code=500, detail=f"服务器内部错误: {str(e)}")

# 保留所有原有辅助接口（保持不变）
@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "service": "Azure TTS兼容服务",
        "version": "2.1 - 异步优化版",
        "direct_pcm": True,
        "sdk_used": "azure.cognitiveservices.speech",
        "concurrent_support": True,
        "debug_mode": True  # 标识当前启用调试模式
    }

@app.get("/")
async def root():
    """根端点"""
    return {
        "message": "Azure TTS兼容IndexTTS接口服务（异步优化版）",
        "version": "2.1",
        "debug_features": [
            "展示原始JSON请求数据",
            "打印解析后的请求参数",
            "详细的处理过程日志",
            "调试模式标识头信息"
        ],
        "endpoints": {
            "POST /tts": "文本转语音接口（接收text和character参数）",
            "GET /health": "健康检查",
            "GET /config": "配置信息"
        }
    }

@app.get("/config")
async def get_config():
    """获取配置信息"""
    safe_config = CONFIG.copy()
    safe_config["api_key"] = "***" + safe_config["api_key"][-4:] if safe_config["api_key"] else "***"
    
    return {
        "service": "Azure TTS兼容服务",
        "sdk_version": speechsdk.__version__,
        "output_format": CONFIG["output_format"],
        "target_audio_format": TARGET_FORMAT,
        "default_voice": CONFIG["voice"],
        "region": CONFIG["region"],
        "concurrent_mode": "异步线程池",
        "max_workers": "动态线程池",
        "debug_mode": True,  # 标识当前启用调试模式
        "features": "Speech SDK原生支持、异步流式输出、规范SSML生成、统一错误处理"
    }

if __name__ == "__main__":
    import uvicorn
    
    # 启动前验证SDK配置
    try:
        init_speech_config()
        logger.info("✅ Speech SDK初始化成功")
    except Exception as e:
        logger.error(f"❌ Speech SDK初始化失败: {str(e)}")
        raise
    
    logger.info("🚀 Azure TTS服务器（异步优化版）启动中...")
    logger.info(f"⏰ 启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"📍 服务地址: http://0.0.0.0:11996")
    logger.info(f"🔊 音频格式: {CONFIG['output_format']}")
    logger.info(f"🎯 SDK版本: {speechsdk.__version__}")
    logger.info(f"🎤 默认音色: {CONFIG['voice']} (可通过AZURE_DEFAULT_VOICE环境变量配置)")
    logger.info("🔧 调试模式: 已启用（将展示请求JSON数据）")  # 新增调试模式提示
    logger.info("=" * 60)
    
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=12996,
        log_level="debug"  # 启动时使用debug级别日志
    )

"""高级音频处理工具"""

import os
import io
import base64
import json
from typing import Dict, Any, List, Optional, Union
from pathlib import Path
import tempfile
import asyncio
from datetime import datetime

try:
    import librosa
    import soundfile as sf
    import numpy as np
    AUDIO_LIBS_AVAILABLE = True
except ImportError:
    AUDIO_LIBS_AVAILABLE = False

try:
    import speech_recognition as sr
    SPEECH_RECOGNITION_AVAILABLE = True
except ImportError:
    SPEECH_RECOGNITION_AVAILABLE = False

try:
    from pydub import AudioSegment
    from pydub.effects import normalize, compress_dynamic_range
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False

from .base_tool import BaseToolImpl, ToolResult, ToolParameter
from ..services.qwen_llm import QwenLLM


class AdvancedAudioTool(BaseToolImpl):
    """高级音频处理工具，支持音频分析、格式转换、语音识别、语音合成等功能"""
    
    def __init__(self, llm: Optional[QwenLLM] = None):
        self.llm = llm
        self._parameters = []
        self.supported_formats = {'.mp3', '.wav', '.flac', '.aac', '.ogg', '.m4a', '.wma'}
        
        # 检查依赖库可用性
        self.capabilities = {
            'audio_analysis': AUDIO_LIBS_AVAILABLE,
            'format_conversion': PYDUB_AVAILABLE,
            'speech_recognition': SPEECH_RECOGNITION_AVAILABLE,
            'audio_enhancement': PYDUB_AVAILABLE
        }
        self._setup_parameters()
        
    @property
    def name(self) -> str:
        return "advanced_audio_tool"
    
    @property
    def description(self) -> str:
        return "高级音频处理工具，支持音频分析、格式转换、语音识别、音频效果处理等功能"
    
    def _setup_parameters(self) -> None:
        """设置工具参数"""
        self._parameters = [
            ToolParameter(
                name="action",
                type="string",
                description="操作类型：analyze(分析), convert(格式转换), transcribe(语音识别), enhance(音频增强), trim(裁剪), merge(合并), extract_features(特征提取)",
                required=True
            ),
            ToolParameter(
                name="audio_path",
                type="string",
                description="音频文件路径",
                required=True
            ),
            ToolParameter(
                name="output_path",
                type="string",
                description="输出文件路径（可选）",
                required=False
            ),
            ToolParameter(
                name="target_format",
                type="string",
                description="目标格式：wav, mp3, flac, ogg, m4a, aac",
                required=False
            ),
            ToolParameter(
                name="quality",
                type="string",
                description="音频质量：low, medium, high",
                required=False
            ),
            ToolParameter(
                name="start_time",
                type="float",
                description="开始时间（秒）",
                required=False
            ),
            ToolParameter(
                name="end_time",
                type="float",
                description="结束时间（秒）",
                required=False
            ),
            ToolParameter(
                name="language",
                type="string",
                description="语音识别语言代码（如：zh-CN, en-US）",
                required=False
            ),
            ToolParameter(
                name="enhance_type",
                type="string",
                description="增强类型：normalize(标准化), denoise(降噪), amplify(放大), compress(压缩)",
                required=False
            ),
            ToolParameter(
                name="second_audio_path",
                type="string",
                description="第二个音频文件路径（用于合并）",
                required=False
            )
        ]
    
    @property
    def parameters(self) -> List[ToolParameter]:
        """获取工具参数列表"""
        return self._parameters
    
    async def _execute_impl(self, **kwargs) -> Any:
        """执行音频处理操作"""
        action = kwargs.pop('action')
        audio_path = kwargs.get('audio_path')
        
        if not audio_path or not os.path.exists(audio_path):
            return ToolResult.error_result("音频文件不存在")
        
        # 检查文件格式
        file_ext = Path(audio_path).suffix.lower()
        if file_ext not in self.supported_formats:
            return ToolResult.error_result(f"不支持的音频格式: {file_ext}")
        
        # 检查功能可用性
        if action == 'analyze' and not self.capabilities['audio_analysis']:
            return ToolResult.error_result("音频分析功能不可用，请安装 librosa 和 soundfile")
        
        if action in ['convert', 'enhance', 'trim', 'merge'] and not self.capabilities['format_conversion']:
            return ToolResult.error_result("音频处理功能不可用，请安装 pydub")
        
        if action == 'transcribe' and not self.capabilities['speech_recognition']:
            return ToolResult.error_result("语音识别功能不可用，请安装 SpeechRecognition")
        
        result = await self._process_audio(action, audio_path, **kwargs)
        
        return ToolResult.success_result(result)
    
    async def _process_audio(self, action: str, audio_path: str, **kwargs) -> Dict[str, Any]:
        """处理音频"""
        if action == "analyze":
            return await self._analyze_audio(audio_path, **kwargs)
        elif action == "convert":
            return await self._convert_audio(audio_path, **kwargs)
        elif action == "transcribe":
            return await self._transcribe_audio(audio_path, **kwargs)
        elif action == "enhance":
            return await self._enhance_audio(audio_path, **kwargs)
        elif action == "trim":
            return await self._trim_audio(audio_path, **kwargs)
        elif action == "merge":
            return await self._merge_audio(audio_path, **kwargs)
        elif action == "extract_features":
            return await self._extract_features(audio_path, **kwargs)
        else:
            raise ValueError(f"不支持的操作: {action}")
    
    async def _analyze_audio(self, audio_path: str, **kwargs) -> Dict[str, Any]:
        """分析音频"""
        if not AUDIO_LIBS_AVAILABLE:
            raise ImportError("需要安装 librosa 和 soundfile")
        
        # 加载音频
        y, sr = librosa.load(audio_path)
        
        # 基本信息
        duration = len(y) / sr
        
        # 音频特征分析
        # 音量分析
        rms = librosa.feature.rms(y=y)[0]
        avg_volume = np.mean(rms)
        max_volume = np.max(rms)
        
        # 频谱分析
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        avg_spectral_centroid = np.mean(spectral_centroids)
        
        # 零交叉率
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        avg_zcr = np.mean(zcr)
        
        # MFCC特征
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        
        # 节拍检测
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
        
        # 音调检测
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        
        analysis = {
            "file_info": {
                "path": audio_path,
                "duration": duration,
                "sample_rate": sr,
                "samples": len(y),
                "channels": 1 if y.ndim == 1 else y.shape[0]
            },
            "audio_features": {
                "avg_volume": float(avg_volume),
                "max_volume": float(max_volume),
                "avg_spectral_centroid": float(avg_spectral_centroid),
                "avg_zero_crossing_rate": float(avg_zcr),
                "tempo": float(tempo),
                "beat_count": len(beats)
            },
            "mfcc_features": {
                "mean": np.mean(mfccs, axis=1).tolist(),
                "std": np.std(mfccs, axis=1).tolist()
            }
        }
        
        # 音频质量评估
        if avg_volume < 0.01:
            analysis["quality_assessment"] = "音量过低"
        elif avg_volume > 0.8:
            analysis["quality_assessment"] = "音量过高，可能失真"
        else:
            analysis["quality_assessment"] = "音量正常"
        
        return analysis
    
    async def _convert_audio(self, audio_path: str, **kwargs) -> Dict[str, Any]:
        """转换音频格式"""
        if not PYDUB_AVAILABLE:
            raise ImportError("需要安装 pydub")
        
        target_format = kwargs.get('target_format', 'wav')
        output_path = kwargs.get('output_path')
        quality = kwargs.get('quality', 'medium')
        
        if not output_path:
            # 自动生成输出路径
            input_path = Path(audio_path)
            output_path = str(input_path.with_suffix(f'.{target_format}'))
        
        # 加载音频
        audio = AudioSegment.from_file(audio_path)
        
        # 设置质量参数
        export_params = {}
        if target_format == 'mp3':
            if quality == 'low':
                export_params['bitrate'] = '128k'
            elif quality == 'medium':
                export_params['bitrate'] = '192k'
            elif quality == 'high':
                export_params['bitrate'] = '320k'
        
        # 导出音频
        audio.export(output_path, format=target_format, **export_params)
        
        return {
            "action": "convert",
            "input_path": audio_path,
            "output_path": output_path,
            "target_format": target_format,
            "quality": quality,
            "file_size": os.path.getsize(output_path),
            "duration": len(audio) / 1000.0
        }
    
    async def _transcribe_audio(self, audio_path: str, **kwargs) -> Dict[str, Any]:
        """语音识别"""
        if not SPEECH_RECOGNITION_AVAILABLE:
            raise ImportError("需要安装 SpeechRecognition")
        
        language = kwargs.get('language', 'zh-CN')
        
        # 初始化识别器
        r = sr.Recognizer()
        
        # 如果不是WAV格式，先转换
        if not audio_path.lower().endswith('.wav'):
            if not PYDUB_AVAILABLE:
                raise ImportError("需要安装 pydub 来转换音频格式")
            
            audio = AudioSegment.from_file(audio_path)
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                audio.export(temp_file.name, format='wav')
                wav_path = temp_file.name
        else:
            wav_path = audio_path
        
        try:
            # 加载音频文件
            with sr.AudioFile(wav_path) as source:
                # 调整环境噪音
                r.adjust_for_ambient_noise(source)
                # 录制音频
                audio_data = r.record(source)
            
            # 尝试多种识别引擎
            results = {}
            
            # Google Speech Recognition
            try:
                text = r.recognize_google(audio_data, language=language)
                results['google'] = text
            except sr.UnknownValueError:
                results['google'] = "无法识别语音"
            except sr.RequestError as e:
                results['google'] = f"Google API错误: {e}"
            
            # 如果有其他识别引擎，可以添加
            
            # 清理临时文件
            if wav_path != audio_path:
                os.unlink(wav_path)
            
            return {
                "action": "transcribe",
                "input_path": audio_path,
                "language": language,
                "results": results,
                "best_result": results.get('google', '识别失败')
            }
            
        except Exception as e:
            # 清理临时文件
            if wav_path != audio_path and os.path.exists(wav_path):
                os.unlink(wav_path)
            raise e
    
    async def _enhance_audio(self, audio_path: str, **kwargs) -> Dict[str, Any]:
        """音频增强"""
        if not PYDUB_AVAILABLE:
            raise ImportError("需要安装 pydub")
        
        enhance_type = kwargs.get('enhance_type', 'normalize')
        output_path = kwargs.get('output_path')
        
        if not output_path:
            input_path = Path(audio_path)
            output_path = str(input_path.with_stem(f"{input_path.stem}_enhanced"))
        
        # 加载音频
        audio = AudioSegment.from_file(audio_path)
        
        if enhance_type == 'normalize':
            enhanced_audio = normalize(audio)
        elif enhance_type == 'amplify':
            # 增加6dB
            enhanced_audio = audio + 6
        elif enhance_type == 'compress':
            enhanced_audio = compress_dynamic_range(audio)
        elif enhance_type == 'denoise':
            # 简单的降噪：高通滤波
            enhanced_audio = audio.high_pass_filter(300)
        else:
            raise ValueError(f"不支持的增强类型: {enhance_type}")
        
        # 导出增强后的音频
        enhanced_audio.export(output_path, format="wav")
        
        return {
            "action": "enhance",
            "enhance_type": enhance_type,
            "input_path": audio_path,
            "output_path": output_path,
            "original_duration": len(audio) / 1000.0,
            "enhanced_duration": len(enhanced_audio) / 1000.0
        }
    
    async def _trim_audio(self, audio_path: str, **kwargs) -> Dict[str, Any]:
        """裁剪音频"""
        if not PYDUB_AVAILABLE:
            raise ImportError("需要安装 pydub")
        
        start_time = kwargs.get('start_time', 0)
        end_time = kwargs.get('end_time')
        output_path = kwargs.get('output_path')
        
        # 加载音频
        audio = AudioSegment.from_file(audio_path)
        
        # 转换时间为毫秒
        start_ms = int(start_time * 1000)
        end_ms = int(end_time * 1000) if end_time else len(audio)
        
        # 裁剪音频
        trimmed_audio = audio[start_ms:end_ms]
        
        if not output_path:
            input_path = Path(audio_path)
            output_path = str(input_path.with_stem(f"{input_path.stem}_trimmed"))
        
        # 导出裁剪后的音频
        trimmed_audio.export(output_path, format="wav")
        
        return {
            "action": "trim",
            "input_path": audio_path,
            "output_path": output_path,
            "start_time": start_time,
            "end_time": end_time or (len(audio) / 1000.0),
            "original_duration": len(audio) / 1000.0,
            "trimmed_duration": len(trimmed_audio) / 1000.0
        }
    
    async def _merge_audio(self, audio_path: str, **kwargs) -> Dict[str, Any]:
        """合并音频"""
        if not PYDUB_AVAILABLE:
            raise ImportError("需要安装 pydub")
        
        second_audio_path = kwargs.get('second_audio_path')
        output_path = kwargs.get('output_path')
        
        if not second_audio_path or not os.path.exists(second_audio_path):
            raise ValueError("第二个音频文件不存在")
        
        # 加载音频文件
        audio1 = AudioSegment.from_file(audio_path)
        audio2 = AudioSegment.from_file(second_audio_path)
        
        # 合并音频
        merged_audio = audio1 + audio2
        
        if not output_path:
            input_path = Path(audio_path)
            output_path = str(input_path.with_stem(f"{input_path.stem}_merged"))
        
        # 导出合并后的音频
        merged_audio.export(output_path, format="wav")
        
        return {
            "action": "merge",
            "input_path1": audio_path,
            "input_path2": second_audio_path,
            "output_path": output_path,
            "duration1": len(audio1) / 1000.0,
            "duration2": len(audio2) / 1000.0,
            "merged_duration": len(merged_audio) / 1000.0
        }
    
    async def _extract_features(self, audio_path: str, **kwargs) -> Dict[str, Any]:
        """提取音频特征"""
        if not AUDIO_LIBS_AVAILABLE:
            raise ImportError("需要安装 librosa 和 soundfile")
        
        # 加载音频
        y, sr = librosa.load(audio_path)
        
        # 提取各种特征
        features = {}
        
        # MFCC特征
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        features['mfcc'] = {
            'mean': np.mean(mfccs, axis=1).tolist(),
            'std': np.std(mfccs, axis=1).tolist()
        }
        
        # 色度特征
        chroma = librosa.feature.chroma(y=y, sr=sr)
        features['chroma'] = {
            'mean': np.mean(chroma, axis=1).tolist(),
            'std': np.std(chroma, axis=1).tolist()
        }
        
        # 频谱对比度
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        features['spectral_contrast'] = {
            'mean': np.mean(contrast, axis=1).tolist(),
            'std': np.std(contrast, axis=1).tolist()
        }
        
        # 音调特征
        tonnetz = librosa.feature.tonnetz(y=y, sr=sr)
        features['tonnetz'] = {
            'mean': np.mean(tonnetz, axis=1).tolist(),
            'std': np.std(tonnetz, axis=1).tolist()
        }
        
        # 节拍特征
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
        features['rhythm'] = {
            'tempo': float(tempo),
            'beat_count': len(beats),
            'beat_times': beats.tolist()
        }
        
        return {
            "action": "extract_features",
            "input_path": audio_path,
            "features": features,
            "feature_count": len(features)
        }
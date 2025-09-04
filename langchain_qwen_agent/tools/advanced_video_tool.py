"""高级视频处理工具"""

import os
import io
import base64
import json
from typing import Dict, Any, List, Optional, Union
from pathlib import Path
import tempfile
import asyncio
from datetime import datetime, timedelta

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    from moviepy.editor import VideoFileClip, AudioFileClip, concatenate_videoclips
    import moviepy.video.fx.all as vfx
    MOVIEPY_AVAILABLE = True
except ImportError:
    MOVIEPY_AVAILABLE = False

from .base_tool import BaseToolImpl, ToolResult, ToolParameter
from ..services.qwen_llm import QwenLLM


class AdvancedVideoTool(BaseToolImpl):
    """高级视频处理工具，支持视频分析、格式转换、帧提取、视频编辑等功能"""
    
    def __init__(self, llm: Optional[QwenLLM] = None):
        self.llm = llm
        self._parameters = []
        self.supported_formats = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm'}
        
        # 检查依赖库
        self.capabilities = {
            'video_analysis': CV2_AVAILABLE,
            'video_editing': MOVIEPY_AVAILABLE,
            'frame_extraction': CV2_AVAILABLE,
            'format_conversion': MOVIEPY_AVAILABLE
        }
        self._setup_parameters()
        
    @property
    def name(self) -> str:
        return "advanced_video_tool"
    
    @property
    def description(self) -> str:
        return "高级视频处理工具，支持视频分析、格式转换、帧提取、视频编辑、特效处理等功能"
    
    def _setup_parameters(self) -> None:
        """设置工具参数"""
        self._parameters = [
            ToolParameter(
                name="action",
                type="string",
                description="操作类型：analyze(分析), convert(格式转换), extract_frames(提取帧), trim(裁剪), merge(合并), add_effects(添加特效), extract_audio(提取音频), add_subtitles(添加字幕)",
                required=True
            ),
            ToolParameter(
                name="video_path",
                type="string",
                description="视频文件路径",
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
                description="目标格式：mp4, avi, mov, mkv, webm",
                required=False
            ),
            ToolParameter(
                name="quality",
                type="string",
                description="视频质量：low, medium, high",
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
                name="frame_rate",
                type="integer",
                description="帧率（fps）",
                required=False
            ),
            ToolParameter(
                name="resolution",
                type="string",
                description="分辨率，格式：'width,height'",
                required=False
            ),
            ToolParameter(
                name="effect_type",
                type="string",
                description="特效类型：fade_in, fade_out, speed_up, slow_down, blur, sharpen",
                required=False
            ),
            ToolParameter(
                name="effect_duration",
                type="float",
                description="特效持续时间（秒）",
                required=False
            ),
            ToolParameter(
                name="speed_factor",
                type="float",
                description="速度因子（用于变速）",
                required=False
            ),
            ToolParameter(
                name="second_video_path",
                type="string",
                description="第二个视频文件路径（用于合并）",
                required=False
            ),
            ToolParameter(
                name="subtitle_text",
                type="string",
                description="字幕文本",
                required=False
            ),
            ToolParameter(
                name="subtitle_duration",
                type="float",
                description="字幕显示时长（秒）",
                required=False
            )
        ]
    
    @property
    def parameters(self) -> List[ToolParameter]:
        """获取工具参数列表"""
        return self._parameters
    
    async def _execute_impl(self, **kwargs) -> Any:
        """执行视频处理操作"""
        action = kwargs.pop('action')
        video_path = kwargs.get('video_path')
        
        if not video_path or not os.path.exists(video_path):
            return ToolResult.error_result("视频文件不存在")
        
        # 检查文件格式
        file_ext = Path(video_path).suffix.lower()
        if file_ext not in self.supported_formats:
            return ToolResult.error_result(f"不支持的视频格式: {file_ext}")
        
        # 检查功能可用性
        if action in ['analyze', 'extract_frames'] and not self.capabilities['video_analysis']:
            return ToolResult.error_result("视频分析功能不可用，请安装 opencv-python")
        
        if action in ['convert', 'trim', 'merge', 'add_effects', 'extract_audio'] and not self.capabilities['video_editing']:
            return ToolResult.error_result("视频编辑功能不可用，请安装 moviepy")
        
        result = await self._process_video(action, video_path, **kwargs)
        
        return ToolResult.success_result(result)
    
    async def _process_video(self, action: str, video_path: str, **kwargs) -> Dict[str, Any]:
        """处理视频"""
        if action == "analyze":
            return await self._analyze_video(video_path, **kwargs)
        elif action == "convert":
            return await self._convert_video(video_path, **kwargs)
        elif action == "extract_frames":
            return await self._extract_frames(video_path, **kwargs)
        elif action == "trim":
            return await self._trim_video(video_path, **kwargs)
        elif action == "merge":
            return await self._merge_videos(video_path, **kwargs)
        elif action == "add_effects":
            return await self._add_effects(video_path, **kwargs)
        elif action == "extract_audio":
            return await self._extract_audio(video_path, **kwargs)
        elif action == "add_subtitles":
            return await self._add_subtitles(video_path, **kwargs)
        else:
            raise ValueError(f"不支持的操作: {action}")
    
    async def _analyze_video(self, video_path: str, **kwargs) -> Dict[str, Any]:
        """分析视频"""
        if not CV2_AVAILABLE:
            raise ImportError("需要安装 opencv-python")
        
        # 使用OpenCV分析视频
        cap = cv2.VideoCapture(video_path)
        
        try:
            # 基本信息
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = frame_count / fps if fps > 0 else 0
            
            # 文件大小
            file_size = os.path.getsize(video_path)
            
            # 分析一些帧来获取更多信息
            frame_analysis = []
            sample_frames = min(10, frame_count)  # 最多分析10帧
            
            for i in range(sample_frames):
                frame_pos = int(i * frame_count / sample_frames)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_pos)
                ret, frame = cap.read()
                
                if ret:
                    # 计算帧的基本统计信息
                    mean_brightness = np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                    
                    # 检测边缘（复杂度指标）
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    edges = cv2.Canny(gray, 50, 150)
                    edge_density = np.sum(edges > 0) / (width * height)
                    
                    frame_analysis.append({
                        "frame_number": frame_pos,
                        "timestamp": frame_pos / fps,
                        "brightness": float(mean_brightness),
                        "edge_density": float(edge_density)
                    })
            
            # 计算平均值
            avg_brightness = np.mean([f["brightness"] for f in frame_analysis])
            avg_edge_density = np.mean([f["edge_density"] for f in frame_analysis])
            
            analysis = {
                "file_info": {
                    "path": video_path,
                    "file_size": file_size,
                    "duration": duration,
                    "fps": fps,
                    "frame_count": frame_count,
                    "resolution": {
                        "width": width,
                        "height": height,
                        "aspect_ratio": width / height if height > 0 else 0
                    }
                },
                "video_analysis": {
                    "avg_brightness": avg_brightness,
                    "avg_edge_density": avg_edge_density,
                    "complexity_score": avg_edge_density * 100,  # 简单的复杂度评分
                    "quality_assessment": self._assess_video_quality(avg_brightness, avg_edge_density, width, height)
                },
                "frame_samples": frame_analysis[:5]  # 只返回前5帧的详细信息
            }
            
            # 如果有LLM，进行智能分析
            if self.llm:
                try:
                    # 提取中间帧进行AI分析
                    mid_frame_pos = frame_count // 2
                    cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame_pos)
                    ret, frame = cap.read()
                    
                    if ret:
                        # 转换为base64
                        _, buffer = cv2.imencode('.jpg', frame)
                        frame_base64 = base64.b64encode(buffer).decode()
                        
                        # 使用LLM分析视频内容
                        analysis_prompt = "请分析这个视频帧的内容，包括：场景、对象、动作、风格、质量等。"
                        llm_analysis = await self.llm.generate_response(
                            analysis_prompt,
                            images=[frame_base64]
                        )
                        analysis["ai_analysis"] = llm_analysis
                except Exception as e:
                    analysis["ai_analysis_error"] = str(e)
            
            return analysis
            
        finally:
            cap.release()
    
    def _assess_video_quality(self, brightness: float, edge_density: float, width: int, height: int) -> str:
        """评估视频质量"""
        issues = []
        
        if brightness < 50:
            issues.append("视频过暗")
        elif brightness > 200:
            issues.append("视频过亮")
        
        if edge_density < 0.01:
            issues.append("图像模糊或细节不足")
        
        if width < 720 or height < 480:
            issues.append("分辨率较低")
        
        if not issues:
            return "质量良好"
        else:
            return "; ".join(issues)
    
    async def _convert_video(self, video_path: str, **kwargs) -> Dict[str, Any]:
        """转换视频格式"""
        if not MOVIEPY_AVAILABLE:
            raise ImportError("需要安装 moviepy")
        
        target_format = kwargs.get('target_format', 'mp4')
        output_path = kwargs.get('output_path')
        quality = kwargs.get('quality', 'medium')
        resolution = kwargs.get('resolution')
        frame_rate = kwargs.get('frame_rate')
        
        if not output_path:
            input_path = Path(video_path)
            output_path = str(input_path.with_suffix(f'.{target_format}'))
        
        # 加载视频
        clip = VideoFileClip(video_path)
        
        try:
            # 设置分辨率
            if resolution:
                try:
                    width, height = map(int, resolution.split(','))
                    clip = clip.resize((width, height))
                except ValueError:
                    raise ValueError("分辨率格式错误，应为 'width,height'")
            
            # 设置帧率
            if frame_rate:
                clip = clip.set_fps(frame_rate)
            
            # 设置质量参数
            codec = 'libx264'
            bitrate = None
            
            if quality == 'low':
                bitrate = '500k'
            elif quality == 'medium':
                bitrate = '1000k'
            elif quality == 'high':
                bitrate = '2000k'
            
            # 导出视频
            write_kwargs = {
                'codec': codec,
                'audio_codec': 'aac'
            }
            
            if bitrate:
                write_kwargs['bitrate'] = bitrate
            
            clip.write_videofile(output_path, **write_kwargs)
            
            return {
                "action": "convert",
                "input_path": video_path,
                "output_path": output_path,
                "target_format": target_format,
                "quality": quality,
                "original_duration": clip.duration,
                "file_size": os.path.getsize(output_path),
                "resolution": f"{clip.w}x{clip.h}"
            }
            
        finally:
            clip.close()
    
    async def _extract_frames(self, video_path: str, **kwargs) -> Dict[str, Any]:
        """提取视频帧"""
        if not CV2_AVAILABLE:
            raise ImportError("需要安装 opencv-python")
        
        output_path = kwargs.get('output_path', 'frames')
        start_time = kwargs.get('start_time', 0)
        end_time = kwargs.get('end_time')
        frame_rate = kwargs.get('frame_rate', 1)  # 每秒提取的帧数
        
        # 创建输出目录
        os.makedirs(output_path, exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps
            
            if end_time is None:
                end_time = duration
            
            # 计算提取间隔
            interval = int(fps / frame_rate)
            
            extracted_frames = []
            frame_count = 0
            
            # 跳转到开始时间
            start_frame = int(start_time * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                current_time = cap.get(cv2.CAP_PROP_POS_FRAMES) / fps
                
                if current_time > end_time:
                    break
                
                if frame_count % interval == 0:
                    # 保存帧
                    timestamp = f"{current_time:.2f}s"
                    frame_filename = f"frame_{len(extracted_frames):06d}_{timestamp}.jpg"
                    frame_path = os.path.join(output_path, frame_filename)
                    
                    cv2.imwrite(frame_path, frame)
                    
                    extracted_frames.append({
                        "frame_number": len(extracted_frames),
                        "timestamp": current_time,
                        "filename": frame_filename,
                        "path": frame_path
                    })
                
                frame_count += 1
            
            return {
                "action": "extract_frames",
                "input_path": video_path,
                "output_directory": output_path,
                "extracted_count": len(extracted_frames),
                "time_range": f"{start_time}s - {end_time}s",
                "frame_rate": frame_rate,
                "frames": extracted_frames[:10]  # 只返回前10帧的信息
            }
            
        finally:
            cap.release()
    
    async def _trim_video(self, video_path: str, **kwargs) -> Dict[str, Any]:
        """裁剪视频"""
        if not MOVIEPY_AVAILABLE:
            raise ImportError("需要安装 moviepy")
        
        start_time = kwargs.get('start_time', 0)
        end_time = kwargs.get('end_time')
        output_path = kwargs.get('output_path')
        
        if not output_path:
            input_path = Path(video_path)
            output_path = str(input_path.with_stem(f"{input_path.stem}_trimmed"))
        
        # 加载视频
        clip = VideoFileClip(video_path)
        
        try:
            # 裁剪视频
            if end_time is None:
                end_time = clip.duration
            
            trimmed_clip = clip.subclip(start_time, end_time)
            
            # 导出裁剪后的视频
            trimmed_clip.write_videofile(output_path, codec='libx264', audio_codec='aac')
            
            return {
                "action": "trim",
                "input_path": video_path,
                "output_path": output_path,
                "start_time": start_time,
                "end_time": end_time,
                "original_duration": clip.duration,
                "trimmed_duration": trimmed_clip.duration
            }
            
        finally:
            clip.close()
    
    async def _merge_videos(self, video_path: str, **kwargs) -> Dict[str, Any]:
        """合并视频"""
        if not MOVIEPY_AVAILABLE:
            raise ImportError("需要安装 moviepy")
        
        second_video_path = kwargs.get('second_video_path')
        output_path = kwargs.get('output_path')
        
        if not second_video_path or not os.path.exists(second_video_path):
            raise ValueError("第二个视频文件不存在")
        
        if not output_path:
            input_path = Path(video_path)
            output_path = str(input_path.with_stem(f"{input_path.stem}_merged"))
        
        # 加载视频
        clip1 = VideoFileClip(video_path)
        clip2 = VideoFileClip(second_video_path)
        
        try:
            # 合并视频
            merged_clip = concatenate_videoclips([clip1, clip2])
            
            # 导出合并后的视频
            merged_clip.write_videofile(output_path, codec='libx264', audio_codec='aac')
            
            return {
                "action": "merge",
                "input_path1": video_path,
                "input_path2": second_video_path,
                "output_path": output_path,
                "duration1": clip1.duration,
                "duration2": clip2.duration,
                "merged_duration": merged_clip.duration
            }
            
        finally:
            clip1.close()
            clip2.close()
    
    async def _add_effects(self, video_path: str, **kwargs) -> Dict[str, Any]:
        """添加视频特效"""
        if not MOVIEPY_AVAILABLE:
            raise ImportError("需要安装 moviepy")
        
        effect_type = kwargs.get('effect_type', 'fade_in')
        effect_duration = kwargs.get('effect_duration', 1.0)
        speed_factor = kwargs.get('speed_factor', 1.0)
        output_path = kwargs.get('output_path')
        
        if not output_path:
            input_path = Path(video_path)
            output_path = str(input_path.with_stem(f"{input_path.stem}_{effect_type}"))
        
        # 加载视频
        clip = VideoFileClip(video_path)
        
        try:
            # 应用特效
            if effect_type == 'fade_in':
                clip = clip.fadein(effect_duration)
            elif effect_type == 'fade_out':
                clip = clip.fadeout(effect_duration)
            elif effect_type == 'speed_up':
                clip = clip.fx(vfx.speedx, speed_factor)
            elif effect_type == 'slow_down':
                clip = clip.fx(vfx.speedx, 1.0 / speed_factor)
            elif effect_type == 'blur':
                clip = clip.fx(vfx.blur, 2)
            else:
                raise ValueError(f"不支持的特效类型: {effect_type}")
            
            # 导出处理后的视频
            clip.write_videofile(output_path, codec='libx264', audio_codec='aac')
            
            return {
                "action": "add_effects",
                "effect_type": effect_type,
                "input_path": video_path,
                "output_path": output_path,
                "original_duration": VideoFileClip(video_path).duration,
                "processed_duration": clip.duration
            }
            
        finally:
            clip.close()
    
    async def _extract_audio(self, video_path: str, **kwargs) -> Dict[str, Any]:
        """提取视频音频"""
        if not MOVIEPY_AVAILABLE:
            raise ImportError("需要安装 moviepy")
        
        output_path = kwargs.get('output_path')
        
        if not output_path:
            input_path = Path(video_path)
            output_path = str(input_path.with_suffix('.wav'))
        
        # 加载视频
        clip = VideoFileClip(video_path)
        
        try:
            # 提取音频
            audio = clip.audio
            
            if audio is None:
                return {
                    "action": "extract_audio",
                    "input_path": video_path,
                    "error": "视频文件不包含音频轨道"
                }
            
            # 导出音频
            audio.write_audiofile(output_path)
            
            return {
                "action": "extract_audio",
                "input_path": video_path,
                "output_path": output_path,
                "duration": audio.duration,
                "file_size": os.path.getsize(output_path)
            }
            
        finally:
            clip.close()
    
    async def _add_subtitles(self, video_path: str, **kwargs) -> Dict[str, Any]:
        """添加字幕（简单实现）"""
        if not MOVIEPY_AVAILABLE:
            raise ImportError("需要安装 moviepy")
        
        subtitle_text = kwargs.get('subtitle_text', 'Sample Subtitle')
        subtitle_duration = kwargs.get('subtitle_duration')
        output_path = kwargs.get('output_path')
        
        if not output_path:
            input_path = Path(video_path)
            output_path = str(input_path.with_stem(f"{input_path.stem}_subtitled"))
        
        # 加载视频
        clip = VideoFileClip(video_path)
        
        try:
            from moviepy.video.tools.subtitles import SubtitlesClip
            
            if subtitle_duration is None:
                subtitle_duration = min(5.0, clip.duration)  # 默认5秒或视频长度
            
            # 创建字幕
            generator = lambda txt: txt.strip()
            subtitles = SubtitlesClip([(0, subtitle_duration, subtitle_text)], generator)
            
            # 合成视频和字幕
            final_clip = clip.set_subtitles(subtitles)
            
            # 导出带字幕的视频
            final_clip.write_videofile(output_path, codec='libx264', audio_codec='aac')
            
            return {
                "action": "add_subtitles",
                "input_path": video_path,
                "output_path": output_path,
                "subtitle_text": subtitle_text,
                "subtitle_duration": subtitle_duration,
                "video_duration": clip.duration
            }
            
        except ImportError:
            # 如果字幕功能不可用，返回错误信息
            return {
                "action": "add_subtitles",
                "input_path": video_path,
                "error": "字幕功能需要额外的依赖库，请参考MoviePy文档"
            }
        finally:
            clip.close()
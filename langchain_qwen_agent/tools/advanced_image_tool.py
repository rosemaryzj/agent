"""高级图像处理工具"""

import base64
import io
import os
from typing import Dict, Any, List, Optional, Union
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import requests
from pathlib import Path
import json
from datetime import datetime

from .base_tool import BaseToolImpl, ToolResult, ToolParameter
from ..services.qwen_llm import QwenLLM


class AdvancedImageTool(BaseToolImpl):
    """高级图像处理工具，支持图像分析、编辑、生成等功能"""
    
    def __init__(self, llm: Optional[QwenLLM] = None):
        super().__init__()
        self.llm = llm
        self.supported_formats = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'}
        
    @property
    def name(self) -> str:
        return "advanced_image_tool"
    
    @property
    def description(self) -> str:
        return "高级图像处理工具，支持图像分析、编辑、滤镜、格式转换、缩放、裁剪等功能"
    
    def _setup_parameters(self) -> None:
        """设置工具参数"""
        self.add_parameter(
            name="action",
            type="string",
            description="图像处理操作类型",
            required=True,
            enum=[
                "analyze",    # 分析图像
                "resize",     # 缩放图像
                "crop",       # 裁剪图像
                "filter",     # 应用滤镜
                "convert",    # 格式转换
                "enhance",    # 图像增强
                "rotate",     # 旋转图像
                "watermark"   # 添加水印
            ]
        )
        self.add_parameter(
            name="image_data",
            type="string",
            description="图像数据（文件路径、URL或base64编码）",
            required=True
        )
        self.add_parameter(
            name="image_format",
            type="string",
            description="图像数据格式",
            required=False,
            default="file",
            enum=["file", "url", "base64"]
        )
        self.add_parameter(
            name="width",
            type="integer",
            description="目标宽度（用于缩放）",
            required=False
        )
        self.add_parameter(
            name="height",
            type="integer",
            description="目标高度（用于缩放）",
            required=False
        )
        self.add_parameter(
            name="x",
            type="integer",
            description="裁剪起始X坐标",
            required=False
        )
        self.add_parameter(
            name="y",
            type="integer",
            description="裁剪起始Y坐标",
            required=False
        )
        self.add_parameter(
            name="crop_width",
            type="integer",
            description="裁剪宽度",
            required=False
        )
        self.add_parameter(
            name="crop_height",
            type="integer",
            description="裁剪高度",
            required=False
        )
        self.add_parameter(
            name="filter_type",
            type="string",
            description="滤镜类型",
            required=False,
            enum=["blur", "sharpen", "edge_enhance", "emboss", "smooth"]
        )
        self.add_parameter(
            name="target_format",
            type="string",
            description="目标格式",
            required=False,
            enum=["JPEG", "PNG", "GIF", "BMP", "TIFF", "WEBP"]
        )
        self.add_parameter(
            name="enhancement_type",
            type="string",
            description="增强类型",
            required=False,
            enum=["brightness", "contrast", "color", "sharpness"]
        )
        self.add_parameter(
            name="factor",
            type="number",
            description="增强因子（0.0-2.0）",
            required=False,
            default=1.0
        )
        self.add_parameter(
            name="angle",
            type="number",
            description="旋转角度",
            required=False
        )
        self.add_parameter(
            name="watermark_text",
            type="string",
            description="水印文字",
            required=False
        )
        self.add_parameter(
            name="watermark_position",
            type="string",
            description="水印位置",
            required=False,
            default="bottom_right",
            enum=["top_left", "top_right", "bottom_left", "bottom_right", "center"]
        )
        self.add_parameter(
            name="output_path",
            type="string",
            description="输出文件路径",
            required=False
        )
    
    async def _execute_impl(self, **kwargs) -> Any:
        """实现抽象方法"""
        action = kwargs.get('action')
        image_path = kwargs.get('image_path')
        
        if not image_path or not os.path.exists(image_path):
            raise ValueError("图像文件不存在")
        
        # 检查文件格式
        file_ext = Path(image_path).suffix.lower()
        if file_ext not in self.supported_formats:
            raise ValueError(f"不支持的图像格式: {file_ext}")
        
        # 打开图像
        with Image.open(image_path) as img:
            result = await self._process_image(img, action, **kwargs)
            
        return result
    
    async def execute(self, **kwargs) -> ToolResult:
        """执行图像处理操作"""
        try:
            action = kwargs.get('action')
            image_path = kwargs.get('image_path')
            
            if not image_path or not os.path.exists(image_path):
                return ToolResult.error_result("图像文件不存在")
            
            # 检查文件格式
            file_ext = Path(image_path).suffix.lower()
            if file_ext not in self.supported_formats:
                return ToolResult.error_result(f"不支持的图像格式: {file_ext}")
            
            # 打开图像
            with Image.open(image_path) as img:
                # 从kwargs中移除action，避免重复传递
                filtered_kwargs = {k: v for k, v in kwargs.items() if k != 'action'}
                result = await self._process_image(img, action, **filtered_kwargs)
                
            return ToolResult.success_result(result)
            
        except Exception as e:
            return ToolResult.error_result(f"图像处理失败: {str(e)}")
    
    async def _process_image(self, img: Image.Image, action: str, **kwargs) -> Dict[str, Any]:
        """处理图像"""
        if action == "analyze":
            return await self._analyze_image(img, **kwargs)
        elif action == "resize":
            return await self._resize_image(img, **kwargs)
        elif action == "crop":
            return await self._crop_image(img, **kwargs)
        elif action == "filter":
            return await self._apply_filter(img, **kwargs)
        elif action == "convert":
            return await self._convert_format(img, **kwargs)
        elif action == "enhance":
            return await self._enhance_image(img, **kwargs)
        elif action == "rotate":
            return await self._rotate_image(img, **kwargs)
        elif action == "watermark":
            return await self._add_watermark(img, **kwargs)
        else:
            raise ValueError(f"不支持的操作: {action}")
    
    async def _analyze_image(self, img: Image.Image, **kwargs) -> Dict[str, Any]:
        """分析图像"""
        # 基本信息
        info = {
            "format": img.format,
            "mode": img.mode,
            "size": img.size,
            "width": img.width,
            "height": img.height,
            "has_transparency": img.mode in ('RGBA', 'LA') or 'transparency' in img.info
        }
        
        # 颜色分析
        if img.mode == 'RGB':
            colors = img.getcolors(maxcolors=256*256*256)
            if colors:
                dominant_color = max(colors, key=lambda x: x[0])[1]
                info["dominant_color"] = dominant_color
        
        # 如果有LLM，进行智能分析
        if self.llm:
            try:
                # 将图像转换为base64
                buffer = io.BytesIO()
                img.save(buffer, format='PNG')
                img_base64 = base64.b64encode(buffer.getvalue()).decode()
                
                # 使用LLM分析图像内容
                analysis_prompt = "请分析这张图像的内容，包括：主要对象、场景、颜色、风格、情感等。"
                llm_analysis = await self.llm.generate_response(
                    analysis_prompt,
                    images=[img_base64]
                )
                info["ai_analysis"] = llm_analysis
            except Exception as e:
                info["ai_analysis_error"] = str(e)
        
        return info
    
    async def _resize_image(self, img: Image.Image, **kwargs) -> Dict[str, Any]:
        """缩放图像"""
        width = kwargs.get('width')
        height = kwargs.get('height')
        output_path = kwargs.get('output_path')
        
        if not width and not height:
            raise ValueError("必须指定宽度或高度")
        
        # 保持宽高比
        if width and not height:
            ratio = width / img.width
            height = int(img.height * ratio)
        elif height and not width:
            ratio = height / img.height
            width = int(img.width * ratio)
        
        resized_img = img.resize((width, height), Image.Resampling.LANCZOS)
        
        if output_path:
            resized_img.save(output_path)
            return {
                "action": "resize",
                "original_size": img.size,
                "new_size": (width, height),
                "output_path": output_path
            }
        else:
            # 返回base64编码的图像
            buffer = io.BytesIO()
            resized_img.save(buffer, format='PNG')
            img_base64 = base64.b64encode(buffer.getvalue()).decode()
            return {
                "action": "resize",
                "original_size": img.size,
                "new_size": (width, height),
                "image_base64": img_base64
            }
    
    async def _crop_image(self, img: Image.Image, **kwargs) -> Dict[str, Any]:
        """裁剪图像"""
        crop_box = kwargs.get('crop_box')
        output_path = kwargs.get('output_path')
        
        if not crop_box:
            raise ValueError("必须指定裁剪区域")
        
        try:
            x, y, width, height = map(int, crop_box.split(','))
            box = (x, y, x + width, y + height)
            cropped_img = img.crop(box)
            
            if output_path:
                cropped_img.save(output_path)
                return {
                    "action": "crop",
                    "crop_box": box,
                    "output_path": output_path
                }
            else:
                buffer = io.BytesIO()
                cropped_img.save(buffer, format='PNG')
                img_base64 = base64.b64encode(buffer.getvalue()).decode()
                return {
                    "action": "crop",
                    "crop_box": box,
                    "image_base64": img_base64
                }
        except ValueError:
            raise ValueError("裁剪区域格式错误，应为 'x,y,width,height'")
    
    async def _apply_filter(self, img: Image.Image, **kwargs) -> Dict[str, Any]:
        """应用滤镜"""
        filter_type = kwargs.get('filter_type', 'blur')
        output_path = kwargs.get('output_path')
        
        if filter_type == 'blur':
            filtered_img = img.filter(ImageFilter.BLUR)
        elif filter_type == 'sharpen':
            filtered_img = img.filter(ImageFilter.SHARPEN)
        elif filter_type == 'emboss':
            filtered_img = img.filter(ImageFilter.EMBOSS)
        elif filter_type == 'edge':
            filtered_img = img.filter(ImageFilter.FIND_EDGES)
        else:
            raise ValueError(f"不支持的滤镜类型: {filter_type}")
        
        if output_path:
            filtered_img.save(output_path)
            return {
                "action": "filter",
                "filter_type": filter_type,
                "output_path": output_path
            }
        else:
            buffer = io.BytesIO()
            filtered_img.save(buffer, format='PNG')
            img_base64 = base64.b64encode(buffer.getvalue()).decode()
            return {
                "action": "filter",
                "filter_type": filter_type,
                "image_base64": img_base64
            }
    
    async def _convert_format(self, img: Image.Image, **kwargs) -> Dict[str, Any]:
        """转换格式"""
        format_type = kwargs.get('format', 'PNG').upper()
        output_path = kwargs.get('output_path')
        quality = kwargs.get('quality', 95)
        
        if not output_path:
            raise ValueError("格式转换必须指定输出路径")
        
        # 处理透明度
        if format_type == 'JPEG' and img.mode in ('RGBA', 'LA'):
            # JPEG不支持透明度，转换为RGB
            background = Image.new('RGB', img.size, (255, 255, 255))
            background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
            img = background
        
        save_kwargs = {}
        if format_type == 'JPEG':
            save_kwargs['quality'] = quality
            save_kwargs['optimize'] = True
        
        img.save(output_path, format=format_type, **save_kwargs)
        
        return {
            "action": "convert",
            "original_format": img.format,
            "new_format": format_type,
            "output_path": output_path,
            "file_size": os.path.getsize(output_path)
        }
    
    async def _enhance_image(self, img: Image.Image, **kwargs) -> Dict[str, Any]:
        """增强图像"""
        enhance_type = kwargs.get('enhance_type', 'brightness')
        factor = kwargs.get('enhance_factor', 1.2)
        output_path = kwargs.get('output_path')
        
        if enhance_type == 'brightness':
            enhancer = ImageEnhance.Brightness(img)
        elif enhance_type == 'contrast':
            enhancer = ImageEnhance.Contrast(img)
        elif enhance_type == 'color':
            enhancer = ImageEnhance.Color(img)
        elif enhance_type == 'sharpness':
            enhancer = ImageEnhance.Sharpness(img)
        else:
            raise ValueError(f"不支持的增强类型: {enhance_type}")
        
        enhanced_img = enhancer.enhance(factor)
        
        if output_path:
            enhanced_img.save(output_path)
            return {
                "action": "enhance",
                "enhance_type": enhance_type,
                "factor": factor,
                "output_path": output_path
            }
        else:
            buffer = io.BytesIO()
            enhanced_img.save(buffer, format='PNG')
            img_base64 = base64.b64encode(buffer.getvalue()).decode()
            return {
                "action": "enhance",
                "enhance_type": enhance_type,
                "factor": factor,
                "image_base64": img_base64
            }
    
    async def _rotate_image(self, img: Image.Image, **kwargs) -> Dict[str, Any]:
        """旋转图像"""
        angle = kwargs.get('rotation_angle', 90)
        output_path = kwargs.get('output_path')
        
        rotated_img = img.rotate(angle, expand=True)
        
        if output_path:
            rotated_img.save(output_path)
            return {
                "action": "rotate",
                "angle": angle,
                "output_path": output_path
            }
        else:
            buffer = io.BytesIO()
            rotated_img.save(buffer, format='PNG')
            img_base64 = base64.b64encode(buffer.getvalue()).decode()
            return {
                "action": "rotate",
                "angle": angle,
                "image_base64": img_base64
            }
    
    async def _add_watermark(self, img: Image.Image, **kwargs) -> Dict[str, Any]:
        """添加水印"""
        watermark_text = kwargs.get('watermark_text', 'Watermark')
        position = kwargs.get('watermark_position', 'bottom-right')
        output_path = kwargs.get('output_path')
        
        # 创建水印图层
        watermark = Image.new('RGBA', img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(watermark)
        
        # 尝试使用系统字体
        try:
            font = ImageFont.truetype("arial.ttf", 36)
        except:
            font = ImageFont.load_default()
        
        # 获取文字尺寸
        bbox = draw.textbbox((0, 0), watermark_text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        # 计算位置
        margin = 20
        if position == 'top-left':
            x, y = margin, margin
        elif position == 'top-right':
            x, y = img.width - text_width - margin, margin
        elif position == 'bottom-left':
            x, y = margin, img.height - text_height - margin
        elif position == 'bottom-right':
            x, y = img.width - text_width - margin, img.height - text_height - margin
        elif position == 'center':
            x, y = (img.width - text_width) // 2, (img.height - text_height) // 2
        else:
            x, y = img.width - text_width - margin, img.height - text_height - margin
        
        # 绘制水印
        draw.text((x, y), watermark_text, font=font, fill=(255, 255, 255, 128))
        
        # 合并图像
        watermarked_img = Image.alpha_composite(img.convert('RGBA'), watermark)
        watermarked_img = watermarked_img.convert('RGB')
        
        if output_path:
            watermarked_img.save(output_path)
            return {
                "action": "watermark",
                "text": watermark_text,
                "position": position,
                "output_path": output_path
            }
        else:
            buffer = io.BytesIO()
            watermarked_img.save(buffer, format='PNG')
            img_base64 = base64.b64encode(buffer.getvalue()).decode()
            return {
                "action": "watermark",
                "text": watermark_text,
                "position": position,
                "image_base64": img_base64
            }
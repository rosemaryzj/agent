"""图片文件处理器实现"""

import os
import base64
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from loguru import logger

try:
    from PIL import Image, ImageStat, ExifTags
    import pytesseract
    IMAGE_AVAILABLE = True
    OCR_AVAILABLE = True
except ImportError as e:
    logger.warning(f"图片处理依赖未安装: {e}")
    Image = None
    ImageStat = None
    ExifTags = None
    pytesseract = None
    IMAGE_AVAILABLE = False
    OCR_AVAILABLE = False

from langchain_qwen_agent.services.file_processor_factory import BaseFileProcessor


class ImageProcessor(BaseFileProcessor):
    """图片文件处理器"""
    
    def __init__(self, allowed_paths: Optional[List[str]] = None, max_file_size: int = 50 * 1024 * 1024):
        """
        初始化图片处理器
        
        Args:
            allowed_paths: 允许访问的路径列表
            max_file_size: 最大文件大小（字节，默认50MB）
        """
        super().__init__(allowed_paths, max_file_size)
        self._check_dependencies()
    
    def _check_dependencies(self):
        """检查必需的依赖项"""
        if not IMAGE_AVAILABLE:
            logger.warning("图片处理功能不可用，请安装依赖: pip install Pillow")
        if not OCR_AVAILABLE:
            logger.warning("OCR功能不可用，请安装依赖: pip install pytesseract")
            logger.info("同时需要安装Tesseract OCR引擎: https://github.com/tesseract-ocr/tesseract")
    
    @property
    def supported_extensions(self) -> List[str]:
        return [".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".tif", ".webp", ".ico"]
    
    @property
    def supported_mime_types(self) -> List[str]:
        return [
            "image/jpeg", "image/png", "image/gif", "image/bmp", 
            "image/tiff", "image/webp", "image/x-icon"
        ]
    
    @property
    def processor_name(self) -> str:
        return "image_processor"
    
    async def extract_content(self, file_path: str, **kwargs) -> Dict[str, Any]:
        """
        提取图片内容
        
        Args:
            file_path: 图片文件路径
            **kwargs: 额外参数
                - extract_text: 是否提取文字 (bool, default: True)
                - extract_metadata: 是否提取元数据 (bool, default: True)
                - generate_description: 是否生成描述 (bool, default: True)
                - ocr_language: OCR语言 (str, default: "chi_sim+eng")
                - resize_for_ocr: 是否为OCR调整大小 (bool, default: True)
                - include_base64: 是否包含base64编码 (bool, default: False)
                
        Returns:
            Dict[str, Any]: 提取的内容和元数据
        """
        if not IMAGE_AVAILABLE:
            return {
                "success": False,
                "error": "图片处理功能不可用",
                "suggestions": [
                    "安装Pillow: pip install Pillow",
                    "安装pytesseract: pip install pytesseract",
                    "安装Tesseract OCR引擎"
                ]
            }
        
        # 验证文件
        validation_result = self.validate_file(file_path)
        if not validation_result["valid"]:
            return {
                "success": False,
                "error": validation_result["error"],
                "suggestions": validation_result.get("suggestions", [])
            }
        
        # 解析参数
        extract_text = kwargs.get("extract_text", True)
        extract_metadata = kwargs.get("extract_metadata", True)
        generate_description = kwargs.get("generate_description", True)
        ocr_language = kwargs.get("ocr_language", "chi_sim+eng")
        resize_for_ocr = kwargs.get("resize_for_ocr", True)
        include_base64 = kwargs.get("include_base64", False)
        
        try:
            # 打开图片
            with Image.open(file_path) as img:
                # 提取基本信息
                image_info = self._extract_image_info(img, file_path)
                
                # 提取内容
                extracted_content = {
                    "image_info": image_info,
                    "text_content": "",
                    "metadata": {},
                    "description": "",
                    "colors": {},
                    "base64_data": ""
                }
                
                # 提取文字（OCR）
                if extract_text and OCR_AVAILABLE:
                    text_result = await self._extract_text_from_image(
                        img, ocr_language, resize_for_ocr
                    )
                    extracted_content["text_content"] = text_result["text"]
                    extracted_content["ocr_confidence"] = text_result.get("confidence", 0)
                
                # 提取元数据
                if extract_metadata:
                    extracted_content["metadata"] = self._extract_image_metadata(img)
                
                # 生成描述
                if generate_description:
                    extracted_content["description"] = self._generate_image_description(img, image_info)
                
                # 分析颜色
                extracted_content["colors"] = self._analyze_colors(img)
                
                # 生成base64编码
                if include_base64:
                    extracted_content["base64_data"] = self._image_to_base64(img, file_path)
                
                return {
                    "success": True,
                    "content": extracted_content["text_content"] or extracted_content["description"],
                    "content_type": "image",
                    "structured_content": extracted_content,
                    "file_info": self.get_file_info(file_path),
                    "metadata": {
                        "processor": self.processor_name,
                        "extraction_method": "pil_pytesseract",
                        "ocr_enabled": extract_text and OCR_AVAILABLE,
                        "text_length": len(extracted_content["text_content"]),
                        "has_text": bool(extracted_content["text_content"].strip())
                    }
                }
                
        except Exception as e:
            logger.error(f"图片内容提取失败: {str(e)}")
            return {
                "success": False,
                "error": f"图片处理失败: {str(e)}",
                "suggestions": [
                    "检查图片文件是否损坏",
                    "确认图片格式是否支持",
                    "检查Tesseract OCR是否正确安装"
                ]
            }
    
    def _extract_image_info(self, img, file_path: str) -> Dict[str, Any]:
        """提取图片基本信息"""
        try:
            return {
                "filename": os.path.basename(file_path),
                "format": img.format,
                "mode": img.mode,
                "size": img.size,
                "width": img.width,
                "height": img.height,
                "aspect_ratio": round(img.width / img.height, 2) if img.height > 0 else 0,
                "has_transparency": img.mode in ("RGBA", "LA") or "transparency" in img.info,
                "is_animated": getattr(img, "is_animated", False),
                "n_frames": getattr(img, "n_frames", 1)
            }
        except Exception as e:
            logger.warning(f"提取图片基本信息时出错: {e}")
            return {"error": str(e)}
    
    async def _extract_text_from_image(self, img, language: str, 
                                     resize_for_ocr: bool) -> Dict[str, Any]:
        """从图片中提取文字"""
        if not OCR_AVAILABLE:
            return {"text": "", "confidence": 0, "error": "OCR功能不可用"}
        
        try:
            # 预处理图片以提高OCR效果
            processed_img = self._preprocess_for_ocr(img, resize_for_ocr)
            
            # 执行OCR
            try:
                # 获取详细的OCR结果
                ocr_data = pytesseract.image_to_data(
                    processed_img, 
                    lang=language, 
                    output_type=pytesseract.Output.DICT
                )
                
                # 提取文本和置信度
                text_parts = []
                confidences = []
                
                for i, text in enumerate(ocr_data['text']):
                    if text.strip():
                        text_parts.append(text)
                        conf = ocr_data['conf'][i]
                        if conf > 0:  # 只考虑有效的置信度
                            confidences.append(conf)
                
                extracted_text = ' '.join(text_parts)
                avg_confidence = sum(confidences) / len(confidences) if confidences else 0
                
                return {
                    "text": extracted_text,
                    "confidence": round(avg_confidence, 2),
                    "word_count": len(text_parts),
                    "language": language
                }
                
            except Exception as ocr_error:
                # 如果详细OCR失败，尝试简单OCR
                logger.warning(f"详细OCR失败，尝试简单OCR: {ocr_error}")
                simple_text = pytesseract.image_to_string(processed_img, lang=language)
                return {
                    "text": simple_text.strip(),
                    "confidence": 0,
                    "word_count": len(simple_text.split()),
                    "language": language,
                    "method": "simple_ocr"
                }
                
        except Exception as e:
            logger.error(f"OCR处理失败: {e}")
            return {
                "text": "",
                "confidence": 0,
                "error": str(e),
                "suggestions": [
                    "检查Tesseract OCR是否正确安装",
                    "确认语言包是否可用",
                    "尝试不同的OCR语言设置"
                ]
            }
    
    def _preprocess_for_ocr(self, img, resize: bool):
        """预处理图片以提高OCR效果"""
        try:
            # 转换为RGB模式
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # 调整大小以提高OCR效果
            if resize:
                # 如果图片太小，放大它
                if img.width < 300 or img.height < 300:
                    scale_factor = max(300 / img.width, 300 / img.height)
                    new_size = (int(img.width * scale_factor), int(img.height * scale_factor))
                    img = img.resize(new_size, Image.Resampling.LANCZOS)
                
                # 如果图片太大，缩小它
                elif img.width > 3000 or img.height > 3000:
                    scale_factor = min(3000 / img.width, 3000 / img.height)
                    new_size = (int(img.width * scale_factor), int(img.height * scale_factor))
                    img = img.resize(new_size, Image.Resampling.LANCZOS)
            
            return img
            
        except Exception as e:
            logger.warning(f"图片预处理失败: {e}")
            return img
    
    def _extract_image_metadata(self, img) -> Dict[str, Any]:
        """提取图片元数据"""
        metadata = {}
        
        try:
            # 提取EXIF数据
            if hasattr(img, '_getexif') and img._getexif():
                exif_data = img._getexif()
                if exif_data:
                    exif_dict = {}
                    for tag_id, value in exif_data.items():
                        tag = ExifTags.TAGS.get(tag_id, tag_id)
                        exif_dict[tag] = str(value)
                    metadata["exif"] = exif_dict
            
            # 提取其他信息
            if img.info:
                metadata["info"] = {k: str(v) for k, v in img.info.items()}
            
            # 添加计算的元数据
            metadata["computed"] = {
                "file_size_category": self._categorize_image_size(img.width, img.height),
                "color_mode": img.mode,
                "pixel_count": img.width * img.height,
                "estimated_quality": self._estimate_image_quality(img)
            }
            
        except Exception as e:
            logger.warning(f"提取图片元数据时出错: {e}")
            metadata["error"] = str(e)
        
        return metadata
    
    def _generate_image_description(self, img, image_info: Dict[str, Any]) -> str:
        """生成图片描述"""
        try:
            description_parts = []
            
            # 基本描述
            width, height = img.size
            format_name = image_info.get("format", "未知格式")
            
            description_parts.append(f"这是一张{width}x{height}像素的{format_name}格式图片")
            
            # 尺寸分类
            size_category = self._categorize_image_size(width, height)
            description_parts.append(f"图片尺寸为{size_category}")
            
            # 颜色模式
            mode = img.mode
            mode_desc = {
                "RGB": "彩色",
                "RGBA": "带透明通道的彩色",
                "L": "灰度",
                "P": "调色板",
                "CMYK": "CMYK彩色"
            }.get(mode, mode)
            description_parts.append(f"颜色模式为{mode_desc}")
            
            # 动画信息
            if image_info.get("is_animated", False):
                frames = image_info.get("n_frames", 1)
                description_parts.append(f"包含{frames}帧的动画图片")
            
            # 透明度信息
            if image_info.get("has_transparency", False):
                description_parts.append("包含透明区域")
            
            return "，".join(description_parts) + "。"
            
        except Exception as e:
            logger.warning(f"生成图片描述时出错: {e}")
            return f"图片处理完成，但生成描述时出错: {str(e)}"
    
    def _analyze_colors(self, img) -> Dict[str, Any]:
        """分析图片颜色"""
        try:
            # 转换为RGB模式进行颜色分析
            if img.mode != 'RGB':
                rgb_img = img.convert('RGB')
            else:
                rgb_img = img
            
            # 获取颜色统计
            stat = ImageStat.Stat(rgb_img)
            
            colors_info = {
                "mean_colors": {
                    "red": round(stat.mean[0], 2),
                    "green": round(stat.mean[1], 2),
                    "blue": round(stat.mean[2], 2)
                },
                "stddev_colors": {
                    "red": round(stat.stddev[0], 2),
                    "green": round(stat.stddev[1], 2),
                    "blue": round(stat.stddev[2], 2)
                }
            }
            
            # 计算整体亮度
            brightness = sum(stat.mean) / 3
            colors_info["brightness"] = round(brightness, 2)
            colors_info["brightness_category"] = (
                "很暗" if brightness < 64 else
                "较暗" if brightness < 128 else
                "中等" if brightness < 192 else
                "较亮"
            )
            
            # 计算颜色变化程度
            color_variation = sum(stat.stddev) / 3
            colors_info["color_variation"] = round(color_variation, 2)
            colors_info["variation_category"] = (
                "单调" if color_variation < 32 else
                "较单调" if color_variation < 64 else
                "丰富" if color_variation < 96 else
                "很丰富"
            )
            
            return colors_info
            
        except Exception as e:
            logger.warning(f"分析图片颜色时出错: {e}")
            return {"error": str(e)}
    
    def _image_to_base64(self, img, file_path: str) -> str:
        """将图片转换为base64编码"""
        try:
            # 获取原始格式
            format_name = img.format or Path(file_path).suffix[1:].upper()
            
            # 如果格式不支持或未知，使用PNG
            if format_name not in ['JPEG', 'PNG', 'GIF', 'BMP', 'TIFF']:
                format_name = 'PNG'
            
            # 转换为字节
            import io
            buffer = io.BytesIO()
            img.save(buffer, format=format_name)
            img_bytes = buffer.getvalue()
            
            # 编码为base64
            base64_string = base64.b64encode(img_bytes).decode('utf-8')
            
            return f"data:image/{format_name.lower()};base64,{base64_string}"
            
        except Exception as e:
            logger.warning(f"转换图片为base64时出错: {e}")
            return ""
    
    def _categorize_image_size(self, width: int, height: int) -> str:
        """分类图片尺寸"""
        pixel_count = width * height
        
        if pixel_count < 100000:  # < 0.1MP
            return "小尺寸"
        elif pixel_count < 1000000:  # < 1MP
            return "中等尺寸"
        elif pixel_count < 5000000:  # < 5MP
            return "大尺寸"
        else:
            return "超大尺寸"
    
    def _estimate_image_quality(self, img) -> str:
        """估算图片质量"""
        try:
            # 基于尺寸和颜色变化估算质量
            pixel_count = img.width * img.height
            
            # 转换为RGB进行分析
            if img.mode != 'RGB':
                rgb_img = img.convert('RGB')
            else:
                rgb_img = img
            
            stat = ImageStat.Stat(rgb_img)
            color_variation = sum(stat.stddev) / 3
            
            # 简单的质量评估
            if pixel_count > 2000000 and color_variation > 50:
                return "高质量"
            elif pixel_count > 500000 and color_variation > 30:
                return "中等质量"
            else:
                return "低质量"
                
        except Exception:
            return "未知"
    
    def get_image_thumbnail(self, file_path: str, size: Tuple[int, int] = (200, 200)) -> Optional[bytes]:
        """生成图片缩略图"""
        if not IMAGE_AVAILABLE:
            return None
        
        try:
            with Image.open(file_path) as img:
                # 创建缩略图
                img.thumbnail(size, Image.Resampling.LANCZOS)
                
                # 转换为字节
                import io
                buffer = io.BytesIO()
                format_name = img.format or 'PNG'
                img.save(buffer, format=format_name)
                return buffer.getvalue()
                
        except Exception as e:
            logger.error(f"生成缩略图失败: {e}")
            return None
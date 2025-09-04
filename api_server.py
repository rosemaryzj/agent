#!/usr/bin/env python3
import sys
from pathlib import Path
from typing import Dict, Any
from datetime import datetime

# 添加项目根目录到Python路径
sys.path.insert(0, str(Path(__file__).parent))

from main import load_config, setup_logging
from langchain_qwen_agent.services.session_agent_manager import SessionAgentManager
from services.session_service import get_session_service, get_session_manager
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
import uvicorn
from contextlib import asynccontextmanager
import uuid
from typing import List, Optional

# API模型定义
class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"

class ChatResponse(BaseModel):
    response: str
    session_id: str
    used_tools: list = []
    relevant_memories: int = 0
    timestamp: str

class StatusResponse(BaseModel):
    status: str
    llm: Dict[str, Any]
    memory: Dict[str, Any]
    tools: Dict[str, Any]
    available_tools: list

class PDFConvertRequest(BaseModel):
    pdf_file: str
    output_path: str = None

class DatabaseBackupRequest(BaseModel):
    backup_type: str = "full"  # full, incremental, schema_only, data_only

class DatabaseRestoreRequest(BaseModel):
    backup_id: str

class DatabaseCleanupRequest(BaseModel):
    retention_days: int = 30

class PDFConvertResponse(BaseModel):
    success: bool
    message: str = None
    input_file: str = None
    output_file: str = None
    method: str = None
    output_size: int = None
    output_size_mb: float = None
    error: str = None

class FileUploadResponse(BaseModel):
    success: bool
    message: str
    file_id: str = None
    file_name: str = None
    file_path: str = None
    file_size: int = None
    file_type: str = None
    error: str = None

class FileListResponse(BaseModel):
    files: List[dict]
    total_count: int

class VoiceToTextResponse(BaseModel):
    success: bool
    text: str = None
    confidence: float = None
    duration: float = None
    error: str = None

class TextToVoiceResponse(BaseModel):
    success: bool
    audio_file_id: str = None
    audio_file_path: str = None
    audio_duration: float = None
    error: str = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时初始化会话管理器
    session_service = get_session_service()
    await session_service.initialize()
    yield
    # 关闭时的清理工作
    await session_service.shutdown()

def create_app() -> FastAPI:
    """创建FastAPI应用"""
    engine = FastAPI(
        title="LangChain Qwen Agent API",
        description="基于LangChain和通义千问的AI智能体API",
        version="1.0.0",
        lifespan=lifespan
    )
    
    # 添加CORS中间件
    engine.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    return engine

app = create_app()

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest, session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """聊天接口"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        # 获取或创建会话Agent
        session_agent = await session_manager.get_or_create_session(request.session_id)
        
        # 确保Agent已初始化
        if not session_agent.is_initialized:
            await session_agent.initialize()
        
        # 处理聊天消息
        result = await session_agent.chat(request.message)
        
        return ChatResponse(
            response=result["response"],
            session_id=session_agent.session_id,
            used_tools=result.get("used_tools", []),
            relevant_memories=result.get("relevant_memories", 0),
            timestamp=datetime.now().isoformat()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"聊天处理失败: {str(e)}")


@app.post("/chat/stream")
async def chat_stream_endpoint(request: ChatRequest, session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """流式聊天接口"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        # 获取或创建会话Agent
        session_agent = await session_manager.get_or_create_session(request.session_id)
        
        # 确保Agent已初始化
        if not session_agent.is_initialized:
            await session_agent.initialize()
        
        async def generate_stream():
            try:
                # 流式处理聊天消息
                async for chunk in session_agent.stream_chat(request.message):
                    # 发送数据块，使用SSE格式
                    yield f"data: {chunk}\n\n"
                
                # 发送结束标记
                yield "data: [DONE]\n\n"
                
            except Exception as err:
                # 发送错误信息
                yield f"data: {{\"error\": \"{str(err)}\"}}\n\n"
        
        return StreamingResponse(
            generate_stream(),
            media_type="text/plain",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Headers": "*"
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"流式聊天处理失败: {str(e)}")


# 文件上传相关配置
UPLOADS_DIR = Path("uploads")
UPLOADS_DIR.mkdir(exist_ok=True)

# 允许的文件类型
ALLOWED_EXTENSIONS = {
    '.pdf', '.doc', '.docx', '.txt', '.md',
    '.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp',
    '.mp3', '.wav', '.m4a', '.ogg'
}

# 最大文件大小 (10MB)
MAX_FILE_SIZE = 10 * 1024 * 1024


@app.post("/upload", response_model=FileUploadResponse)
async def upload_file_endpoint(file: UploadFile = File(...)):
    """文件上传接口"""
    try:
        # 检查文件扩展名
        file_extension = Path(file.filename).suffix.lower()
        if file_extension not in ALLOWED_EXTENSIONS:
            return FileUploadResponse(
                success=False,
                message="不支持的文件类型",
                error=f"不支持的文件类型: {file_extension}"
            )
        
        # 检查文件大小
        file_content = await file.read()
        if len(file_content) > MAX_FILE_SIZE:
            return FileUploadResponse(
                success=False,
                message="文件大小超过限制",
                error=f"文件大小超过 {MAX_FILE_SIZE // (1024*1024)}MB 限制"
            )
        
        # 生成唯一文件ID和文件名
        file_id = str(uuid.uuid4())
        safe_filename = f"{file_id}_{file.filename}"
        file_path = UPLOADS_DIR / safe_filename
        
        # 保存文件
        with open(file_path, "wb") as buffer:
            buffer.write(file_content)
        
        return FileUploadResponse(
            success=True,
            message="文件上传成功",
            file_id=file_id,
            file_name=file.filename,
            file_path=str(file_path),
            file_size=len(file_content),
            file_type=file_extension
        )
        
    except Exception as e:
        return FileUploadResponse(
            success=False,
            message="文件上传失败",
            error=str(e)
        )


@app.get("/files", response_model=FileListResponse)
async def list_files_endpoint():
    """获取已上传文件列表"""
    try:
        files = []
        for file_path in UPLOADS_DIR.glob("*"):
            if file_path.is_file():
                stat = file_path.stat()
                # 从文件名中提取原始文件名
                parts = file_path.name.split("_", 1)
                original_name = parts[1] if len(parts) > 1 else file_path.name
                file_id = parts[0] if len(parts) > 1 else file_path.stem
                
                files.append({
                    "file_id": file_id,
                    "file_name": original_name,
                    "file_path": str(file_path),
                    "file_size": stat.st_size,
                    "file_type": file_path.suffix.lower(),
                    "upload_time": datetime.fromtimestamp(stat.st_ctime).isoformat(),
                    "modified_time": datetime.fromtimestamp(stat.st_mtime).isoformat()
                })
        
        # 按上传时间排序
        files.sort(key=lambda x: x["upload_time"], reverse=True)
        
        return FileListResponse(
            files=files,
            total_count=len(files)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/download/{file_id}")
async def download_file_endpoint(file_id: str):
    """文件下载接口"""
    try:
        # 查找文件
        file_path = None
        for path in UPLOADS_DIR.glob(f"{file_id}_*"):
            if path.is_file():
                file_path = path
                break
        
        if not file_path or not file_path.exists():
            raise HTTPException(status_code=404, detail="文件不存在")
        
        # 获取原始文件名
        parts = file_path.name.split("_", 1)
        original_name = parts[1] if len(parts) > 1 else file_path.name
        
        return FileResponse(
            path=str(file_path),
            filename=original_name,
            media_type='application/octet-stream'
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/files/{file_id}")
async def delete_file_endpoint(file_id: str):
    """删除文件接口"""
    try:
        # 查找并删除文件
        deleted = False
        for file_path in UPLOADS_DIR.glob(f"{file_id}_*"):
            if file_path.is_file():
                file_path.unlink()
                deleted = True
                break
        
        if not deleted:
            raise HTTPException(status_code=404, detail="文件不存在")
        
        return {"success": True, "message": "文件删除成功"}
        
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        error_msg = f"聊天处理错误: {str(e)}"
        print(f"ERROR: {error_msg}")
        print(f"TRACEBACK: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=error_msg)


@app.get("/status")
async def status_endpoint(session_id: str = None, session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """获取系统状态"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        if session_id:
            # 查询特定会话状态
            session_agent = await session_manager.get_session(session_id)
            if not session_agent:
                raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")
            
            status = await session_agent.get_status()
            return status
        else:
            # 查询管理器整体状态
            system_status = await session_manager.get_system_status()
            return system_status
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/clear/{session_id}")
async def clear_session_endpoint(session_id: str, session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """清除指定会话"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        session_agent = await session_manager.get_session(session_id)
        if not session_agent:
            return {"success": False, "session_id": session_id, "error": "会话不存在"}
        
        # 清理会话数据
        success = await session_agent.clear_session()
        
        # 可选：完全移除会话
        # await session_manager.remove_session(session_id)
        
        return {"success": success, "session_id": session_id}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/optimize")
async def optimize_endpoint(session_id: str = None, session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """优化指定会话或系统"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        if session_id:
            # 优化特定会话
            session_agent = await session_manager.get_session(session_id)
            if not session_agent:
                raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")
            
            result = await session_agent.optimize_performance()
            return result
        else:
            # 优化所有会话
            results = []
            sessions = await session_manager.get_all_sessions()
            
            for sid, session_agent in sessions.items():
                if session_agent:
                    result = await session_agent.optimize_performance()
                    result["session_id"] = sid
                    results.append(result)
            
            return {"optimized_sessions": results, "total_sessions": len(results)}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tools")
async def tools_endpoint(session_id: str = None, session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """工具列表接口"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        if session_id:
            # 获取特定会话的工具信息
            session_agent = await session_manager.get_session(session_id)
            if not session_agent:
                raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")
            
            status = await session_agent.get_status()
            return {
                "session_id": session_id,
                "available_tools": status.get("available_tools", []),
                "tool_stats": status.get("tools", {})
            }
        else:
            # 获取管理器级别的工具信息
            sessions = await session_manager.get_all_sessions()
            
            # 从任意一个已初始化的会话获取工具列表
            available_tools = []
            for session_agent in sessions.values():
                if session_agent and session_agent.is_initialized:
                    status = await session_agent.get_status()
                    available_tools = status.get("available_tools", [])
                    break
            
            return {
                "available_tools": available_tools
            }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_endpoint(session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """健康检查接口"""
    if not session_manager:
        raise HTTPException(status_code=503, detail="会话管理器未初始化")
    
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/voice_to_text", response_model=VoiceToTextResponse)
async def voice_to_text_endpoint(file: UploadFile = File(...)):
    """语音转文字API"""
    try:
        # 检查文件类型
        if not file.filename.lower().endswith(('.mp3', '.wav', '.m4a', '.ogg', '.webm')):
            return VoiceToTextResponse(
                success=False,
                error="不支持的音频格式，请上传 MP3、WAV、M4A、OGG 或 WEBM 格式的文件"
            )
        
        # 检查文件大小
        content = await file.read()
        if len(content) > MAX_FILE_SIZE:
            return VoiceToTextResponse(
                success=False,
                error=f"文件大小超过限制 ({MAX_FILE_SIZE // (1024*1024)}MB)"
            )
        
        # 保存临时文件
        temp_file_id = str(uuid.uuid4())
        temp_file_path = UPLOADS_DIR / f"temp_audio_{temp_file_id}{Path(file.filename).suffix}"
        
        with open(temp_file_path, "wb") as f:
            f.write(content)
        
        try:
            # 这里应该集成实际的语音识别服务
            # 目前返回模拟结果
            import time
            time.sleep(1)  # 模拟处理时间
            
            # 模拟语音识别结果
            mock_text = "这是一段模拟的语音识别结果，实际应用中需要集成真实的语音识别服务。"
            
            return VoiceToTextResponse(
                success=True,
                text=mock_text,
                confidence=0.95,
                duration=len(content) / (1024 * 16)  # 估算音频时长
            )
            
        finally:
            # 清理临时文件
            if temp_file_path.exists():
                temp_file_path.unlink()
                
    except Exception as e:
        return VoiceToTextResponse(
             success=False,
             error=f"语音转文字处理失败: {str(e)}"
         )

@app.post("/text_to_voice", response_model=TextToVoiceResponse)
async def text_to_voice_endpoint(text: str = Form(...), voice: str = Form("default")):
    """文字转语音API"""
    try:
        # 检查文本长度
        if len(text.strip()) == 0:
            return TextToVoiceResponse(
                success=False,
                error="文本内容不能为空"
            )
        
        if len(text) > 1000:
            return TextToVoiceResponse(
                success=False,
                error="文本长度不能超过1000个字符"
            )
        
        # 生成音频文件ID
        audio_file_id = str(uuid.uuid4())
        audio_file_path = UPLOADS_DIR / f"tts_{audio_file_id}.mp3"
        
        # 这里应该集成实际的文字转语音服务
        # 目前创建一个模拟的音频文件
        import time
        time.sleep(2)  # 模拟处理时间
        
        # 创建一个简单的模拟音频文件（实际应用中应该是真实的TTS生成）
        mock_audio_content = b"\x00" * 1024  # 模拟音频数据
        
        with open(audio_file_path, "wb") as f:
            f.write(mock_audio_content)
        
        # 保存文件信息到文件列表
        file_info = {
            "id": audio_file_id,
            "name": f"tts_{audio_file_id}.mp3",
            "path": str(audio_file_path),
            "size": len(mock_audio_content),
            "type": "audio/mpeg",
            "upload_time": datetime.now().isoformat(),
            "is_tts": True,
            "original_text": text[:100] + "..." if len(text) > 100 else text
        }
        
        return TextToVoiceResponse(
            success=True,
            audio_file_id=audio_file_id,
            audio_file_path=str(audio_file_path),
            audio_duration=len(text) * 0.1  # 估算音频时长（每个字符0.1秒）
        )
        
    except Exception as e:
        return TextToVoiceResponse(
            success=False,
            error=f"文字转语音处理失败: {str(e)}"
        )


# 添加新的会话管理接口
@app.post("/sessions/{session_id}/remove")
async def remove_session_endpoint(session_id: str, session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """移除会话接口"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        success = await session_manager.remove_session(session_id)
        
        return {"success": success, "session_id": session_id}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sessions")
async def list_sessions_endpoint(session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """列出所有会话接口"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        system_status = await session_manager.get_system_status()
        return system_status
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sessions/{session_id}/history")
async def get_session_history_endpoint(session_id: str, session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """获取指定会话的历史消息"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        # 获取会话实例
        session_agent = await session_manager.get_session(session_id)
        if not session_agent:
            raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")
        
        # 通过conversation_manager获取会话的对话历史
        history = session_agent.conversation_manager.get_conversation_history(session_id)
        
        # 将消息转换为API响应格式
        messages = []
        for msg in history:
            messages.append({
                "type": "human" if msg.role.value == "user" else "assistant",
                "content": msg.content,
                "timestamp": msg.timestamp.isoformat() if msg.timestamp else None,
                "message_id": getattr(msg, 'message_id', None)
            })
        
        return {
            "session_id": session_id,
            "messages": messages
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/convert_pdf_to_word", response_model=PDFConvertResponse)
async def convert_pdf_to_word_endpoint(request: PDFConvertRequest):
    """PDF转Word转换接口"""
    try:
        # 导入转换工具
        from langchain_qwen_agent.tools.enhanced_pdf_converter import EnhancedPDFToWordTool
        
        # 创建转换工具实例
        converter = EnhancedPDFToWordTool()
        
        # 执行转换
        result = await converter.execute(
            pdf_path=request.pdf_file,
            output_path=request.output_path,
            preserve_images=True,
            preserve_formatting=True
        )
        
        if result["success"]:
            return PDFConvertResponse(
                success=True,
                message="PDF转换为Word文档成功完成",
                input_file=result["input_file"],
                output_file=result["output_file"],
                method=result.get("method", "enhanced_conversion"),
                output_size=result.get("output_size"),
                output_size_mb=result.get("output_size_mb")
            )
        else:
            return PDFConvertResponse(
                success=False,
                error=result.get("error", "转换失败")
            )
            
    except Exception as e:
        return PDFConvertResponse(
            success=False,
            error=f"转换过程中发生错误: {str(e)}"
        )

@app.post("/convert_file/{file_id}", response_model=PDFConvertResponse)
async def convert_uploaded_file_endpoint(file_id: str):
    """转换已上传的PDF文件为Word"""
    try:
        # 查找文件
        file_path = None
        for file in UPLOADS_DIR.glob(f"{file_id}_*"):
            if file.suffix.lower() == '.pdf':
                file_path = file
                break
        
        if not file_path or not file_path.exists():
            raise HTTPException(status_code=404, detail="文件未找到")
        
        # 生成输出文件路径
        output_path = file_path.with_suffix('.docx')
        
        # 导入转换工具
        from langchain_qwen_agent.tools.enhanced_pdf_converter import EnhancedPDFToWordTool
        
        # 创建转换工具实例
        converter = EnhancedPDFToWordTool()
        
        # 执行转换
        result = await converter.execute(
            pdf_path=str(file_path),
            output_path=str(output_path),
            preserve_images=True,
            preserve_formatting=True
        )
        
        if result["success"]:
            return PDFConvertResponse(
                success=True,
                message="PDF转换为Word文档成功完成",
                input_file=result["input_file"],
                output_file=result["output_file"],
                method=result.get("method", "enhanced_conversion"),
                output_size=result.get("output_size"),
                output_size_mb=result.get("output_size_mb")
            )
        else:
            return PDFConvertResponse(
                success=False,
                error=result.get("error", "转换失败")
            )
            
    except Exception as e:
        return PDFConvertResponse(
            success=False,
            error=f"转换过程中发生错误: {str(e)}"
        )


# 数据库管理接口
@app.post("/database/backup")
async def create_database_backup_endpoint(request: DatabaseBackupRequest, session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """创建数据库备份"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        backup_id = await session_manager.create_database_backup(request.backup_type)
        
        if backup_id:
            return {
                "success": True,
                "backup_id": backup_id,
                "backup_type": request.backup_type,
                "message": "数据库备份已开始创建"
            }
        else:
            return {
                "success": False,
                "error": "备份管理器未启用或创建备份失败"
            }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/database/restore")
async def restore_database_backup_endpoint(request: DatabaseRestoreRequest, session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """恢复数据库备份"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        success = await session_manager.restore_database_backup(request.backup_id)
        
        return {
            "success": success,
            "backup_id": request.backup_id,
            "message": "数据库备份恢复成功" if success else "数据库备份恢复失败"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/database/backups")
async def list_database_backups_endpoint(session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """列出所有数据库备份"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        if not session_manager.backup_manager:
            return {"backups": [], "message": "备份管理器未启用"}
        
        backups = session_manager.backup_manager.list_backups()
        backup_list = [backup.to_dict() for backup in backups]
        
        return {
            "backups": backup_list,
            "total_count": len(backup_list)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/database/backups/{backup_id}")
async def delete_database_backup_endpoint(backup_id: str, session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """删除数据库备份"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        if not session_manager.backup_manager:
            raise HTTPException(status_code=503, detail="备份管理器未启用")
        
        success = session_manager.backup_manager.delete_backup(backup_id)
        
        return {
            "success": success,
            "backup_id": backup_id,
            "message": "备份删除成功" if success else "备份删除失败"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/database/cleanup")
async def cleanup_database_endpoint(request: DatabaseCleanupRequest, session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """清理数据库"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        result = await session_manager.cleanup_database(request.retention_days)
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/database/health")
async def get_database_health_endpoint(session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """获取数据库健康状态"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        health_info = await session_manager.get_database_health()
        
        return health_info
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/database/optimize")
async def optimize_database_endpoint(session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """优化数据库性能"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        result = await session_manager.optimize_database_performance()
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 新增的工具优化相关API模型
class ToolExecutionRequest(BaseModel):
    user_input: str
    session_id: str = "default"
    max_tools: int = 3

class ToolExecutionResponse(BaseModel):
    success: bool
    results: List[Dict[str, Any]]
    total_tools: int
    successful_tools: int
    execution_time: float
    error: str = None

class ToolReportRequest(BaseModel):
    time_range_hours: int = 24

class ToolConfigRequest(BaseModel):
    tool_name: str
    max_retries: int = None
    base_delay: float = None
    backoff_factor: float = None
    cache_ttl: int = None


# 新增的工具优化相关API端点
@app.post("/tools/execute", response_model=ToolExecutionResponse)
async def execute_tools_intelligently_endpoint(request: ToolExecutionRequest, session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """智能工具执行接口"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        # 获取或创建会话Agent
        session_agent = await session_manager.get_or_create_session(request.session_id)
        
        # 确保Agent已初始化
        if not session_agent.is_initialized:
            await session_agent.initialize()
        
        # 智能执行工具
        result = await session_agent.agent.execute_tools_intelligently(
            request.user_input, request.session_id, request.max_tools
        )
        
        return ToolExecutionResponse(**result)
        
    except Exception as e:
        return ToolExecutionResponse(
            success=False,
            results=[],
            total_tools=0,
            successful_tools=0,
            execution_time=0.0,
            error=str(e)
        )


@app.get("/tools/report")
async def get_tool_execution_report_endpoint(time_range_hours: int = 24, session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """获取工具执行报告"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        # 获取一个示例会话来访问报告功能
        sessions = await session_manager.get_all_sessions()
        if not sessions:
            # 创建临时会话
            temp_agent = await session_manager.get_or_create_session("temp_report")
            if not temp_agent.is_initialized:
                await temp_agent.initialize()
            report = await temp_agent.agent.get_tool_execution_report(time_range_hours)
        else:
            # 使用第一个可用会话
            session_agent = list(sessions.values())[0]
            report = await session_agent.agent.get_tool_execution_report(time_range_hours)
        
        return report
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tools/statistics")
async def get_tool_statistics_endpoint(session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """获取工具统计信息"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        # 获取一个示例会话来访问统计功能
        sessions = await session_manager.get_all_sessions()
        if not sessions:
            # 创建临时会话
            temp_agent = await session_manager.get_or_create_session("temp_stats")
            if not temp_agent.is_initialized:
                await temp_agent.initialize()
            stats = temp_agent.agent.get_tool_selection_statistics()
        else:
            # 使用第一个可用会话
            session_agent = list(sessions.values())[0]
            stats = session_agent.agent.get_tool_selection_statistics()
        
        return stats
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/tools/configure")
async def configure_tool_endpoint(request: ToolConfigRequest, session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """配置工具参数"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        # 获取所有会话并更新配置
        sessions = await session_manager.get_all_sessions()
        updated_sessions = 0
        
        for session_agent in sessions.values():
            if session_agent.is_initialized:
                # 配置重试策略
                if all(param is not None for param in [request.max_retries, request.base_delay, request.backoff_factor]):
                    session_agent.agent.configure_tool_retry(
                        request.tool_name, request.max_retries, 
                        request.base_delay, request.backoff_factor
                    )
                
                # 配置缓存TTL
                if request.cache_ttl is not None:
                    session_agent.agent.configure_tool_cache_ttl(
                        request.tool_name, request.cache_ttl
                    )
                
                updated_sessions += 1
        
        return {
            "success": True,
            "message": f"已更新 {updated_sessions} 个会话的工具配置",
            "tool_name": request.tool_name,
            "updated_sessions": updated_sessions
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tools/monitoring")
async def get_tool_monitoring_endpoint(session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """获取工具监控信息"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        # 获取一个示例会话来访问监控功能
        sessions = await session_manager.get_all_sessions()
        if not sessions:
            # 创建临时会话
            temp_agent = await session_manager.get_or_create_session("temp_monitor")
            if not temp_agent.is_initialized:
                await temp_agent.initialize()
            monitoring_info = temp_agent.agent.tool_monitor.get_system_overview()
        else:
            # 使用第一个可用会话
            session_agent = list(sessions.values())[0]
            monitoring_info = session_agent.agent.tool_monitor.get_system_overview()
        
        return monitoring_info
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tools/status/{tool_name}")
async def get_tool_status_endpoint(tool_name: str, session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """获取特定工具状态"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        # 获取一个示例会话来访问工具状态
        sessions = await session_manager.get_all_sessions()
        if not sessions:
            # 创建临时会话
            temp_agent = await session_manager.get_or_create_session("temp_tool_status")
            if not temp_agent.is_initialized:
                await temp_agent.initialize()
            tool_status = temp_agent.agent.tool_monitor.get_tool_status(tool_name)
        else:
            # 使用第一个可用会话
            session_agent = list(sessions.values())[0]
            tool_status = session_agent.agent.tool_monitor.get_tool_status(tool_name)
        
        return tool_status
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/tools/cache/clear")
async def clear_tool_cache_endpoint(session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """清除工具缓存"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        # 清空所有会话的工具缓存
        sessions = await session_manager.get_all_sessions()
        cleared_sessions = 0
        
        for session_agent in sessions.values():
            if session_agent.is_initialized:
                session_agent.agent.optimized_tool_executor.clear_cache()
                cleared_sessions += 1
        
        return {
            "success": True,
            "message": f"已清空 {cleared_sessions} 个会话的工具缓存",
            "cleared_sessions": cleared_sessions
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/tools/statistics/reset")
async def reset_tool_statistics_endpoint(session_manager: Optional[SessionAgentManager] = Depends(get_session_manager)):
    """重置工具统计信息"""
    try:
        if not session_manager:
            raise HTTPException(status_code=503, detail="会话管理器未初始化")
        
        # 重置所有会话的工具统计
        sessions = await session_manager.get_all_sessions()
        reset_sessions = 0
        
        for session_agent in sessions.values():
            if session_agent.is_initialized:
                session_agent.agent.optimized_tool_executor.reset_statistics()
                reset_sessions += 1
        
        return {
            "success": True,
            "message": f"已重置 {reset_sessions} 个会话的工具统计信息",
            "reset_sessions": reset_sessions
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def main():
    """主函数"""
    print("启动智能体API服务器...")
    
    # 从配置文件读取API配置
    try:
        config = load_config()
        host = getattr(config, 'api_host', '0.0.0.0')
        port = getattr(config, 'api_port', 8000)
        debug = getattr(config, 'debug', False)
    except:
        host = '0.0.0.0'
        port = 8000
        debug = False
    
    print(f"服务器将在 http://{host}:{port} 启动")
    print("API文档: http://localhost:8000/docs")
    
    # 启动服务器
    uvicorn.run(
        "api_server:app",
        host=host,
        port=port,
        reload=debug,
        log_level="info"
    )


if __name__ == "__main__":
    main()
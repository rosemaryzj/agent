"""高级推理工具"""

import ast
import math
import re
import json
import sympy
from typing import Dict, Any, List, Optional, Union
from datetime import datetime
import asyncio
import subprocess
import tempfile
import os
from pathlib import Path

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

from .base_tool import BaseToolImpl, ToolResult, ToolParameter
from ..services.qwen_llm import QwenLLM


class AdvancedReasoningTool(BaseToolImpl):
    """高级推理工具，支持逻辑推理、数学计算、代码生成和分析等功能"""
    
    def __init__(self, llm: Optional[QwenLLM] = None):
        super().__init__()
        self.llm = llm
        self._setup_parameters()
        
        # 支持的编程语言
        self.supported_languages = {'python', 'javascript', 'java', 'cpp', 'c', 'go', 'rust'}
        
        # 数学常量和函数
        self.math_context = {
            'pi': math.pi,
            'e': math.e,
            'sin': math.sin,
            'cos': math.cos,
            'tan': math.tan,
            'log': math.log,
            'log10': math.log10,
            'sqrt': math.sqrt,
            'abs': abs,
            'pow': pow,
            'exp': math.exp,
            'factorial': math.factorial,
            'gcd': math.gcd,
            'lcm': lambda a, b: abs(a * b) // math.gcd(a, b)
        }
        
        if NUMPY_AVAILABLE:
            self.math_context.update({
                'np': np,
                'array': np.array,
                'matrix': np.matrix,
                'zeros': np.zeros,
                'ones': np.ones,
                'eye': np.eye,
                'dot': np.dot,
                'cross': np.cross,
                'linalg': np.linalg
            })
        
    @property
    def name(self) -> str:
        return "advanced_reasoning_tool"
    
    @property
    def description(self) -> str:
        return "高级推理工具，支持逻辑推理、数学计算、代码生成、算法分析、数据分析等功能"
    
    def _setup_parameters(self) -> None:
        """设置工具参数"""
        self.add_parameter(
            name="task_type",
            type="string",
            description="任务类型：math_calculation(数学计算), logical_reasoning(逻辑推理), code_generation(代码生成), code_analysis(代码分析), algorithm_design(算法设计), data_analysis(数据分析), problem_solving(问题解决)",
            required=True
        )
        self.add_parameter(
            name="problem",
            type="string",
            description="问题描述或表达式",
            required=True
        )
        self.add_parameter(
            name="language",
            type="string",
            description="编程语言（用于代码生成/分析）：python, javascript, java, cpp, c, go, rust",
            required=False
        )
        self.add_parameter(
            name="context",
            type="string",
            description="额外的上下文信息或约束条件",
            required=False
        )
        self.add_parameter(
            name="variables",
            type="string",
            description="变量定义（JSON格式），如：{'x': 5, 'y': 10}",
            required=False
        )
        self.add_parameter(
            name="execute_code",
            type="boolean",
            description="是否执行生成的代码（仅限Python）",
            required=False
        )
        self.add_parameter(
            name="step_by_step",
            type="boolean",
            description="是否提供逐步解析",
            required=False
        )
    
    async def _execute_impl(self, **kwargs) -> Any:
        """实现基类的抽象方法"""
        task_type = kwargs.get('task_type')
        problem = kwargs.get('problem')
        
        if not problem:
            raise ValueError("问题描述不能为空")
        
        # 从kwargs中移除已经提取的参数，避免重复传递
        filtered_kwargs = {k: v for k, v in kwargs.items() if k not in ['task_type', 'problem']}
        
        return await self._process_reasoning_task(task_type, problem, **filtered_kwargs)
    
    async def _process_reasoning_task(self, task_type: str, problem: str, **kwargs) -> Dict[str, Any]:
        """处理推理任务"""
        if task_type == "math_calculation":
            return await self._math_calculation(problem, **kwargs)
        elif task_type == "logical_reasoning":
            return await self._logical_reasoning(problem, **kwargs)
        elif task_type == "code_generation":
            return await self._code_generation(problem, **kwargs)
        elif task_type == "code_analysis":
            return await self._code_analysis(problem, **kwargs)
        elif task_type == "algorithm_design":
            return await self._algorithm_design(problem, **kwargs)
        elif task_type == "data_analysis":
            return await self._data_analysis(problem, **kwargs)
        elif task_type == "problem_solving":
            return await self._problem_solving(problem, **kwargs)
        else:
            raise ValueError(f"不支持的任务类型: {task_type}")
    
    async def _math_calculation(self, expression: str, **kwargs) -> Dict[str, Any]:
        """数学计算"""
        variables = kwargs.get('variables', '{}')
        step_by_step = kwargs.get('step_by_step', False)
        
        try:
            # 解析变量
            if isinstance(variables, str):
                var_dict = json.loads(variables)
            else:
                var_dict = variables or {}
            
            # 合并数学上下文和用户变量
            context = {**self.math_context, **var_dict}
            
            result = {
                "task_type": "math_calculation",
                "expression": expression,
                "variables": var_dict
            }
            
            # 尝试符号计算
            try:
                # 使用sympy进行符号计算
                expr = sympy.sympify(expression)
                
                # 如果有变量，进行数值计算
                if var_dict:
                    numeric_result = float(expr.subs(var_dict))
                    result["numeric_result"] = numeric_result
                
                # 符号结果
                result["symbolic_result"] = str(expr)
                
                # 简化表达式
                simplified = sympy.simplify(expr)
                result["simplified"] = str(simplified)
                
                # 如果需要逐步解析
                if step_by_step:
                    steps = []
                    
                    # 展开表达式
                    expanded = sympy.expand(expr)
                    if expanded != expr:
                        steps.append(f"展开: {expanded}")
                    
                    # 因式分解
                    factored = sympy.factor(expr)
                    if factored != expr:
                        steps.append(f"因式分解: {factored}")
                    
                    # 求导（如果包含变量）
                    free_symbols = expr.free_symbols
                    if free_symbols:
                        for symbol in free_symbols:
                            derivative = sympy.diff(expr, symbol)
                            steps.append(f"对{symbol}求导: {derivative}")
                    
                    result["steps"] = steps
                
            except Exception as sympy_error:
                # 如果sympy失败，尝试直接计算
                try:
                    numeric_result = eval(expression, {"__builtins__": {}}, context)
                    result["numeric_result"] = numeric_result
                    result["calculation_method"] = "direct_evaluation"
                except Exception as eval_error:
                    result["error"] = f"计算失败: {str(eval_error)}"
            
            # 如果有LLM，提供详细解释
            if self.llm and step_by_step:
                explanation_prompt = f"请详细解释数学表达式 '{expression}' 的计算过程和结果。"
                if var_dict:
                    explanation_prompt += f" 其中变量值为: {var_dict}"
                
                explanation = await self.llm.generate_response(explanation_prompt)
                result["explanation"] = explanation
            
            return result
            
        except Exception as e:
            return {
                "task_type": "math_calculation",
                "expression": expression,
                "error": str(e)
            }
    
    async def _logical_reasoning(self, problem: str, **kwargs) -> Dict[str, Any]:
        """逻辑推理"""
        step_by_step = kwargs.get('step_by_step', False)
        context = kwargs.get('context', '')
        
        result = {
            "task_type": "logical_reasoning",
            "problem": problem,
            "context": context
        }
        
        # 简单的逻辑模式识别
        logical_patterns = {
            "if.*then": "条件推理",
            "all.*are": "全称量词",
            "some.*are": "存在量词",
            "either.*or": "析取推理",
            "not.*and": "德摩根定律",
            "if and only if": "双条件"
        }
        
        detected_patterns = []
        for pattern, description in logical_patterns.items():
            if re.search(pattern, problem.lower()):
                detected_patterns.append(description)
        
        result["detected_patterns"] = detected_patterns
        
        # 如果有LLM，进行详细推理
        if self.llm:
            reasoning_prompt = f"请对以下逻辑问题进行推理分析：\n{problem}"
            if context:
                reasoning_prompt += f"\n\n上下文：{context}"
            
            if step_by_step:
                reasoning_prompt += "\n\n请提供逐步的推理过程。"
            
            reasoning_result = await self.llm.generate_response(reasoning_prompt)
            result["reasoning_analysis"] = reasoning_result
        
        return result
    
    async def _code_generation(self, problem: str, **kwargs) -> Dict[str, Any]:
        """代码生成"""
        language = kwargs.get('language', 'python')
        context = kwargs.get('context', '')
        execute_code = kwargs.get('execute_code', False)
        
        if language not in self.supported_languages:
            raise ValueError(f"不支持的编程语言: {language}")
        
        result = {
            "task_type": "code_generation",
            "problem": problem,
            "language": language,
            "context": context
        }
        
        # 如果有LLM，生成代码
        if self.llm:
            code_prompt = f"请用{language}编写代码来解决以下问题：\n{problem}"
            if context:
                code_prompt += f"\n\n额外要求：{context}"
            
            code_prompt += f"\n\n请提供完整的、可运行的{language}代码，并包含注释。"
            
            generated_code = await self.llm.generate_response(code_prompt)
            result["generated_code"] = generated_code
            
            # 如果是Python代码且需要执行
            if language == 'python' and execute_code:
                execution_result = await self._execute_python_code(generated_code)
                result["execution_result"] = execution_result
        
        return result
    
    async def _execute_python_code(self, code: str) -> Dict[str, Any]:
        """安全执行Python代码"""
        try:
            # 提取代码块（如果包含在markdown中）
            code_match = re.search(r'```python\n(.*?)\n```', code, re.DOTALL)
            if code_match:
                code = code_match.group(1)
            
            # 创建临时文件
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(code)
                temp_file = f.name
            
            try:
                # 执行代码
                process = subprocess.run(
                    ['python', temp_file],
                    capture_output=True,
                    text=True,
                    timeout=10  # 10秒超时
                )
                
                return {
                    "success": process.returncode == 0,
                    "stdout": process.stdout,
                    "stderr": process.stderr,
                    "return_code": process.returncode
                }
                
            finally:
                # 清理临时文件
                os.unlink(temp_file)
                
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "error": "代码执行超时"
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    async def _code_analysis(self, code: str, **kwargs) -> Dict[str, Any]:
        """代码分析"""
        language = kwargs.get('language', 'python')
        
        result = {
            "task_type": "code_analysis",
            "language": language,
            "code_length": len(code)
        }
        
        if language == 'python':
            # Python代码静态分析
            try:
                tree = ast.parse(code)
                
                # 分析代码结构
                analysis = {
                    "functions": [],
                    "classes": [],
                    "imports": [],
                    "variables": [],
                    "complexity_score": 0
                }
                
                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef):
                        analysis["functions"].append({
                            "name": node.name,
                            "args": [arg.arg for arg in node.args.args],
                            "line": node.lineno
                        })
                        analysis["complexity_score"] += 1
                    
                    elif isinstance(node, ast.ClassDef):
                        analysis["classes"].append({
                            "name": node.name,
                            "line": node.lineno
                        })
                        analysis["complexity_score"] += 2
                    
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            analysis["imports"].append(alias.name)
                    
                    elif isinstance(node, ast.ImportFrom):
                        module = node.module or ''
                        for alias in node.names:
                            analysis["imports"].append(f"{module}.{alias.name}")
                    
                    elif isinstance(node, ast.Assign):
                        for target in node.targets:
                            if isinstance(target, ast.Name):
                                analysis["variables"].append(target.id)
                    
                    elif isinstance(node, (ast.For, ast.While, ast.If)):
                        analysis["complexity_score"] += 1
                
                result["static_analysis"] = analysis
                
            except SyntaxError as e:
                result["syntax_error"] = str(e)
        
        # 如果有LLM，进行详细分析
        if self.llm:
            analysis_prompt = f"请分析以下{language}代码的质量、性能、可读性和潜在问题：\n\n```{language}\n{code}\n```"
            
            code_review = await self.llm.generate_response(analysis_prompt)
            result["ai_analysis"] = code_review
        
        return result
    
    async def _algorithm_design(self, problem: str, **kwargs) -> Dict[str, Any]:
        """算法设计"""
        language = kwargs.get('language', 'python')
        context = kwargs.get('context', '')
        
        result = {
            "task_type": "algorithm_design",
            "problem": problem,
            "language": language
        }
        
        # 算法复杂度分析关键词
        complexity_keywords = {
            "sort": "O(n log n)",
            "search": "O(log n) 或 O(n)",
            "graph": "O(V + E)",
            "dynamic programming": "O(n²) 或更高",
            "greedy": "O(n log n)",
            "divide and conquer": "O(n log n)"
        }
        
        suggested_complexity = []
        for keyword, complexity in complexity_keywords.items():
            if keyword in problem.lower():
                suggested_complexity.append(f"{keyword}: {complexity}")
        
        result["suggested_complexity"] = suggested_complexity
        
        # 如果有LLM，设计算法
        if self.llm:
            design_prompt = f"请为以下问题设计一个高效的算法：\n{problem}"
            if context:
                design_prompt += f"\n\n约束条件：{context}"
            
            design_prompt += f"\n\n请提供：\n1. 算法思路\n2. 时间复杂度分析\n3. 空间复杂度分析\n4. {language}实现代码"
            
            algorithm_design = await self.llm.generate_response(design_prompt)
            result["algorithm_design"] = algorithm_design
        
        return result
    
    async def _data_analysis(self, problem: str, **kwargs) -> Dict[str, Any]:
        """数据分析"""
        context = kwargs.get('context', '')
        
        result = {
            "task_type": "data_analysis",
            "problem": problem,
            "context": context
        }
        
        # 检查可用的数据分析库
        available_tools = []
        if NUMPY_AVAILABLE:
            available_tools.append("NumPy")
        if PANDAS_AVAILABLE:
            available_tools.append("Pandas")
        
        result["available_tools"] = available_tools
        
        # 数据分析方法建议
        analysis_methods = {
            "correlation": "相关性分析",
            "regression": "回归分析",
            "classification": "分类分析",
            "clustering": "聚类分析",
            "time series": "时间序列分析",
            "statistics": "统计分析"
        }
        
        suggested_methods = []
        for keyword, method in analysis_methods.items():
            if keyword in problem.lower():
                suggested_methods.append(method)
        
        result["suggested_methods"] = suggested_methods
        
        # 如果有LLM，提供分析建议
        if self.llm:
            analysis_prompt = f"请为以下数据分析问题提供解决方案：\n{problem}"
            if context:
                analysis_prompt += f"\n\n数据背景：{context}"
            
            analysis_prompt += "\n\n请提供：\n1. 数据预处理步骤\n2. 适合的分析方法\n3. Python代码示例\n4. 结果解释方法"
            
            analysis_solution = await self.llm.generate_response(analysis_prompt)
            result["analysis_solution"] = analysis_solution
        
        return result
    
    async def _problem_solving(self, problem: str, **kwargs) -> Dict[str, Any]:
        """通用问题解决"""
        context = kwargs.get('context', '')
        step_by_step = kwargs.get('step_by_step', False)
        
        result = {
            "task_type": "problem_solving",
            "problem": problem,
            "context": context
        }
        
        # 问题类型识别
        problem_types = {
            "optimization": ["minimize", "maximize", "optimal", "best"],
            "search": ["find", "locate", "search", "discover"],
            "classification": ["classify", "categorize", "group", "sort"],
            "prediction": ["predict", "forecast", "estimate", "project"],
            "comparison": ["compare", "contrast", "difference", "similar"]
        }
        
        identified_types = []
        for prob_type, keywords in problem_types.items():
            if any(keyword in problem.lower() for keyword in keywords):
                identified_types.append(prob_type)
        
        result["problem_types"] = identified_types
        
        # 如果有LLM，提供解决方案
        if self.llm:
            solving_prompt = f"请分析并解决以下问题：\n{problem}"
            if context:
                solving_prompt += f"\n\n背景信息：{context}"
            
            if step_by_step:
                solving_prompt += "\n\n请提供详细的逐步解决过程。"
            
            solution = await self.llm.generate_response(solving_prompt)
            result["solution"] = solution
        
        return result
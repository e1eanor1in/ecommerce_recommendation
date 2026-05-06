"""
ReAct Agent模块 (react_agent.py)
=================================

功能描述：
    本模块实现了基于Langchain框架的ReAct Agent，是电商智能推荐系统的核心决策层。
    Agent负责理解用户自然语言输入、提取结构化偏好、调用工具执行推荐任务，
    并生成个性化的推荐解释。

主要类：
    RecommendationAgent: 推荐Agent类

核心功能：
    1. 意图识别：识别用户输入的意图类型（推荐请求、偏好细化、价格查询等）
    2. 偏好提取：从自然语言中提取结构化的用户偏好信息
    3. 工具调用：通过ReAct模式动态调用商品搜索、库存查询等工具
    4. 推荐解释生成：为推荐结果生成自然语言解释
    5. 动态偏好更新：根据用户反馈实时更新偏好

ReAct模式说明：
    ReAct (Reasoning + Acting) 是一种结合推理和行动的Agent范式，
    通过"观察-思考-行动"的循环实现复杂任务的自主完成。

使用示例：
    >>> agent = RecommendationAgent(tools, llm_type='huggingface')
    >>> response = agent.run("我想买一部3000元左右的手机", user_id='user_1')

作者：毕业设计项目
日期：2024年
"""

from langchain.chat_models import ChatOpenAI
from langchain.llms import HuggingFacePipeline
from langchain.agents import initialize_agent, AgentType
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import json


class RecommendationAgent:
    """
    推荐Agent类
    
    基于ReAct范式的智能推荐Agent，负责理解用户意图、提取偏好、
    调用工具并生成推荐解释。
    
    Attributes:
        tools (list): 可调用的工具列表
        llm_type (str): LLM类型，支持'openai'和'huggingface'
        model_name (str): 使用的LLM模型名称
        llm: 初始化后的LLM实例
        memory: 对话记忆模块
        agent: Langchain Agent实例
        user_preferences (dict): 用户偏好存储
        intent_templates (dict): Prompt模板字典
    """
    
    def __init__(self, tools, llm_type='huggingface', model_name='lmsys/vicuna-7b-v1.5'):
        """
        初始化推荐Agent
        
        Args:
            tools (list): 工具列表
            llm_type (str): LLM类型，'openai'或'huggingface'
            model_name (str): 模型名称，默认使用Vicuna-7B
        """
        self.tools = tools
        self.llm_type = llm_type
        self.model_name = model_name
        
        # 初始化LLM
        self.llm = self._initialize_llm()
        
        # 初始化对话记忆
        self.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
        
        # 初始化Agent
        self.agent = self._initialize_agent()
        
        # 用户偏好存储
        self.user_preferences = {}
        
        # 加载Prompt模板
        self.intent_templates = self._load_intent_templates()
    
    def _initialize_llm(self):
        """
        初始化大语言模型
        
        根据配置选择OpenAI API或本地HuggingFace模型。
        
        Returns:
            LLM实例
        """
        if self.llm_type == 'openai':
            # 使用OpenAI API
            return ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7)
        else:
            # 使用本地HuggingFace模型
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16,      # 使用半精度减少显存占用
                device_map="auto",               # 自动分配设备
                load_in_4bit=True                # 4bit量化进一步减少显存
            )
            
            # 创建文本生成pipeline
            pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=512,              # 最大生成长度
                temperature=0.7,                 # 温度参数控制随机性
                top_p=0.95,                      # 核采样参数
                repetition_penalty=1.15          # 重复惩罚
            )
            
            return HuggingFacePipeline(pipeline=pipe)
    
    def _initialize_agent(self):
        """
        初始化Langchain Agent
        
        使用CONVERSATIONAL_REACT_DESCRIPTION类型的Agent，
        支持多轮对话和工具调用。
        
        Returns:
            Agent实例
        """
        return initialize_agent(
            self.tools,
            self.llm,
            agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
            memory=self.memory,
            verbose=True,                        # 打印执行过程
            handle_parsing_errors=True           # 处理解析错误
        )
    
    def _load_intent_templates(self):
        """
        加载Prompt模板
        
        定义用于意图识别、偏好提取、推荐解释等任务的Prompt模板。
        
        Returns:
            dict: Prompt模板字典
        """
        return {
            # 意图识别模板
            'intent_recognition': PromptTemplate(
                input_variables=["user_input"],
                template="""识别用户输入的意图类型。可能的意图包括：
                1. 推荐请求：用户想要获取商品推荐
                2. 偏好细化：用户提供更多偏好信息
                3. 价格查询：用户询问价格相关
                4. 库存查询：用户询问库存状态
                5. 反馈评价：用户对推荐结果进行评价
                6. 其他：无法归类的意图

                用户输入：{user_input}

                请输出意图类型（仅输出数字1-6）："""
            ),
            
            # 偏好提取模板
            'preference_extraction': PromptTemplate(
                input_variables=["user_input", "current_preferences"],
                template="""从用户输入中提取结构化偏好信息。
                当前已有偏好：{current_preferences}

                用户输入：{user_input}

                请提取以下可能的偏好字段（JSON格式）：
                - category: 商品类别
                - brand: 品牌偏好
                - budget: 预算金额
                - price_range: 价格范围（格式如"100-500"）
                - features: 功能需求列表
                - style: 风格偏好

                仅输出JSON："""
            ),
            
            # 推荐解释生成模板
            'recommendation_explanation': PromptTemplate(
                input_variables=["products", "user_preferences"],
                template="""基于用户偏好为推荐商品生成自然语言解释。
                
                用户偏好：{user_preferences}
                
                推荐商品列表：
                {products}
                
                请为每个商品生成一条自然、友好的推荐理由，说明为什么该商品适合用户。
                输出格式：商品名称 - 推荐理由"""
            ),
            
            # 追问问题生成模板
            'follow_up_question': PromptTemplate(
                input_variables=["missing_preferences"],
                template="""根据缺失的偏好信息，生成一个友好的追问问题。
                
                缺失的偏好：{missing_preferences}
                
                请生成一个自然的追问，引导用户提供缺失的信息："""
            )
        }
    
    def recognize_intent(self, user_input):
        """
        识别用户意图
        
        使用LLM分析用户输入，判断其意图类型。
        
        Args:
            user_input (str): 用户输入文本
        
        Returns:
            str: 意图类型，如'推荐请求'、'偏好细化'等
        """
        prompt = self.intent_templates['intent_recognition'].format(user_input=user_input)
        result = self.llm.predict(prompt)
        
        try:
            intent_num = int(result.strip())
            intent_map = {
                1: '推荐请求',
                2: '偏好细化',
                3: '价格查询',
                4: '库存查询',
                5: '反馈评价',
                6: '其他'
            }
            return intent_map.get(intent_num, '其他')
        except ValueError:
            return '其他'
    
    def extract_preferences(self, user_input, user_id='default'):
        """
        提取用户偏好
        
        从用户输入中提取结构化的偏好信息并更新存储。
        
        Args:
            user_input (str): 用户输入文本
            user_id (str): 用户ID
        
        Returns:
            dict: 更新后的用户偏好字典
        """
        # 初始化用户偏好
        if user_id not in self.user_preferences:
            self.user_preferences[user_id] = {}
        
        # 构建Prompt并调用LLM
        prompt = self.intent_templates['preference_extraction'].format(
            user_input=user_input,
            current_preferences=json.dumps(self.user_preferences[user_id], ensure_ascii=False)
        )
        
        result = self.llm.predict(prompt)
        
        # 解析LLM返回的JSON
        try:
            new_preferences = json.loads(result)
            self.user_preferences[user_id].update(new_preferences)
            return self.user_preferences[user_id]
        except json.JSONDecodeError:
            return self.user_preferences[user_id]
    
    def generate_explanation(self, products, user_id='default'):
        """
        生成推荐解释
        
        为推荐的商品列表生成自然语言解释。
        
        Args:
            products (list): 推荐商品列表
            user_id (str): 用户ID
        
        Returns:
            str: 推荐解释文本
        """
        # 构建商品描述文本
        products_text = '\n'.join([
            f"- {p.get('title', p.get('product_id'))}: 价格{p.get('price', 0)}元, 评分{p.get('rating', 0)}"
            for p in products
        ])
        
        # 构建Prompt并调用LLM
        prompt = self.intent_templates['recommendation_explanation'].format(
            products=products_text,
            user_preferences=json.dumps(self.user_preferences.get(user_id, {}), ensure_ascii=False)
        )
        
        return self.llm.predict(prompt)
    
    def generate_follow_up(self, user_id='default'):
        """
        生成追问问题
        
        检查缺失的偏好信息，生成追问问题引导用户补充。
        
        Args:
            user_id (str): 用户ID
        
        Returns:
            str or None: 追问问题文本，如果无需追问则返回None
        """
        preferences = self.user_preferences.get(user_id, {})
        missing = []
        
        # 检查缺失的关键偏好
        if 'category' not in preferences or not preferences['category']:
            missing.append('商品类别')
        if 'budget' not in preferences or not preferences['budget']:
            missing.append('预算')
        if 'brand' not in preferences or not preferences['brand']:
            missing.append('品牌偏好')
        
        # 如果没有缺失信息，返回None
        if not missing:
            return None
        
        # 生成追问问题
        prompt = self.intent_templates['follow_up_question'].format(
            missing_preferences=', '.join(missing)
        )
        
        return self.llm.predict(prompt)
    
    def update_preferences(self, user_id, feedback):
        """
        更新用户偏好
        
        根据用户反馈更新偏好存储，支持动态偏好调整。
        
        Args:
            user_id (str): 用户ID
            feedback (str): 用户反馈文本
        
        Returns:
            dict: 更新后的用户偏好
        """
        if user_id not in self.user_preferences:
            self.user_preferences[user_id] = {}
        
        # 记录反馈信息
        self.user_preferences[user_id]['last_feedback'] = feedback
        
        # 简单的情感分析
        if 'positive' in feedback.lower():
            self.user_preferences[user_id]['satisfaction'] = 'positive'
        elif 'negative' in feedback.lower():
            self.user_preferences[user_id]['satisfaction'] = 'negative'
        
        return self.user_preferences[user_id]
    
    def run(self, user_input, user_id='default'):
        """
        执行推荐Agent主流程
        
        完整的推荐流程：意图识别 -> 偏好提取 -> 工具调用/追问 -> 结果返回
        
        Args:
            user_input (str): 用户输入文本
            user_id (str): 用户ID
        
        Returns:
            str: Agent响应文本
        """
        # 步骤1：识别用户意图
        intent = self.recognize_intent(user_input)
        
        # 步骤2：提取偏好信息
        self.extract_preferences(user_input, user_id)
        
        # 步骤3：根据意图执行不同操作
        if intent == '推荐请求':
            # 检查是否需要追问
            follow_up = self.generate_follow_up(user_id)
            if follow_up:
                return follow_up
            else:
                # 执行推荐
                response = self.agent.run(user_input)
                return response
        elif intent == '偏好细化':
            # 检查是否需要追问
            follow_up = self.generate_follow_up(user_id)
            if follow_up:
                return follow_up
            else:
                return "好的，我已了解您的偏好，正在为您推荐..."
        elif intent == '反馈评价':
            # 更新偏好
            self.update_preferences(user_id, user_input)
            return "感谢您的反馈！我会根据您的意见调整推荐策略。"
        else:
            # 其他意图直接调用Agent处理
            return self.agent.run(user_input)

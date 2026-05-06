from langchain.chat_models import ChatOpenAI
from langchain.llms import HuggingFacePipeline
from langchain.agents import initialize_agent, AgentType
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import json

class RecommendationAgent:
    def __init__(self, tools, llm_type='huggingface', model_name='lmsys/vicuna-7b-v1.5'):
        self.tools = tools
        self.llm_type = llm_type
        self.model_name = model_name
        self.llm = self._initialize_llm()
        self.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
        self.agent = self._initialize_agent()
        self.user_preferences = {}
        self.intent_templates = self._load_intent_templates()
    
    def _initialize_llm(self):
        if self.llm_type == 'openai':
            return ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7)
        else:
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16,
                device_map="auto",
                load_in_4bit=True
            )
            
            pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=512,
                temperature=0.7,
                top_p=0.95,
                repetition_penalty=1.15
            )
            
            return HuggingFacePipeline(pipeline=pipe)
    
    def _initialize_agent(self):
        return initialize_agent(
            self.tools,
            self.llm,
            agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
            memory=self.memory,
            verbose=True,
            handle_parsing_errors=True
        )
    
    def _load_intent_templates(self):
        return {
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
            'recommendation_explanation': PromptTemplate(
                input_variables=["products", "user_preferences"],
                template="""基于用户偏好为推荐商品生成自然语言解释。
                
                用户偏好：{user_preferences}
                
                推荐商品列表：
                {products}
                
                请为每个商品生成一条自然、友好的推荐理由，说明为什么该商品适合用户。
                输出格式：商品名称 - 推荐理由"""
            ),
            'follow_up_question': PromptTemplate(
                input_variables=["missing_preferences"],
                template="""根据缺失的偏好信息，生成一个友好的追问问题。
                
                缺失的偏好：{missing_preferences}
                
                请生成一个自然的追问，引导用户提供缺失的信息："""
            )
        }
    
    def recognize_intent(self, user_input):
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
        if user_id not in self.user_preferences:
            self.user_preferences[user_id] = {}
        
        prompt = self.intent_templates['preference_extraction'].format(
            user_input=user_input,
            current_preferences=json.dumps(self.user_preferences[user_id], ensure_ascii=False)
        )
        
        result = self.llm.predict(prompt)
        
        try:
            new_preferences = json.loads(result)
            self.user_preferences[user_id].update(new_preferences)
            return self.user_preferences[user_id]
        except json.JSONDecodeError:
            return self.user_preferences[user_id]
    
    def generate_explanation(self, products, user_id='default'):
        products_text = '\n'.join([
            f"- {p.get('title', p.get('product_id'))}: 价格{p.get('price', 0)}元, 评分{p.get('rating', 0)}"
            for p in products
        ])
        
        prompt = self.intent_templates['recommendation_explanation'].format(
            products=products_text,
            user_preferences=json.dumps(self.user_preferences.get(user_id, {}), ensure_ascii=False)
        )
        
        return self.llm.predict(prompt)
    
    def generate_follow_up(self, user_id='default'):
        preferences = self.user_preferences.get(user_id, {})
        missing = []
        
        if 'category' not in preferences or not preferences['category']:
            missing.append('商品类别')
        if 'budget' not in preferences or not preferences['budget']:
            missing.append('预算')
        if 'brand' not in preferences or not preferences['brand']:
            missing.append('品牌偏好')
        
        if not missing:
            return None
        
        prompt = self.intent_templates['follow_up_question'].format(
            missing_preferences=', '.join(missing)
        )
        
        return self.llm.predict(prompt)
    
    def update_preferences(self, user_id, feedback):
        if user_id not in self.user_preferences:
            self.user_preferences[user_id] = {}
        
        self.user_preferences[user_id]['last_feedback'] = feedback
        
        if 'positive' in feedback.lower():
            self.user_preferences[user_id]['satisfaction'] = 'positive'
        elif 'negative' in feedback.lower():
            self.user_preferences[user_id]['satisfaction'] = 'negative'
        
        return self.user_preferences[user_id]
    
    def run(self, user_input, user_id='default'):
        intent = self.recognize_intent(user_input)
        self.extract_preferences(user_input, user_id)
        
        if intent == '推荐请求':
            follow_up = self.generate_follow_up(user_id)
            if follow_up:
                return follow_up
            else:
                response = self.agent.run(user_input)
                return response
        elif intent == '偏好细化':
            follow_up = self.generate_follow_up(user_id)
            if follow_up:
                return follow_up
            else:
                return "好的，我已了解您的偏好，正在为您推荐..."
        elif intent == '反馈评价':
            self.update_preferences(user_id, user_input)
            return "感谢您的反馈！我会根据您的意见调整推荐策略。"
        else:
            return self.agent.run(user_input)
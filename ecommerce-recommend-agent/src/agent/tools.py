"""
Agent工具模块 (tools.py)
========================

功能描述：
    本模块定义了电商推荐Agent可调用的工具集，包括商品搜索、库存查询、
    用户画像获取和价格比较等工具。这些工具基于Langchain的BaseTool实现，
    可被ReAct Agent在推荐流程中动态调用。

主要类：
    - ProductSearchTool: 商品搜索工具
    - InventoryCheckTool: 库存查询工具
    - UserProfileTool: 用户画像获取工具
    - PriceComparisonTool: 价格比较工具

使用示例：
    >>> search_tool = ProductSearchTool(product_database)
    >>> results = search_tool._run(query="手机", price_max=3000)

作者：毕业设计项目
日期：2024年
"""

from langchain.tools import BaseTool
from typing import Optional, Type
from pydantic import BaseModel, Field


# ==================== 输入模型定义 ====================

class ProductSearchInput(BaseModel):
    """商品搜索工具的输入参数模型"""
    query: str = Field(description="搜索关键词")
    category: Optional[str] = Field(None, description="商品类别")
    price_min: Optional[float] = Field(None, description="最低价格")
    price_max: Optional[float] = Field(None, description="最高价格")


class InventoryCheckInput(BaseModel):
    """库存查询工具的输入参数模型"""
    product_id: str = Field(description="商品ID")


class UserProfileInput(BaseModel):
    """用户画像工具的输入参数模型"""
    user_id: str = Field(description="用户ID")


# ==================== 工具类定义 ====================

class ProductSearchTool(BaseTool):
    """
    商品搜索工具
    
    根据关键词、类别、价格范围等条件搜索商品，
    返回匹配的商品列表。
    
    Attributes:
        name (str): 工具名称
        description (str): 工具描述
        product_database (dict): 商品数据库
    """
    
    name = "product_search"
    description = "搜索商品，根据关键词、类别、价格范围查找商品"
    args_schema: Type[BaseModel] = ProductSearchInput
    
    def __init__(self, product_database):
        """
        初始化商品搜索工具
        
        Args:
            product_database (dict): 商品数据库，key为商品ID，value为商品信息字典
        """
        super().__init__()
        self.product_database = product_database
    
    def _run(self, query: str, category: Optional[str] = None, 
             price_min: Optional[float] = None, price_max: Optional[float] = None):
        """
        执行商品搜索
        
        根据提供的条件在商品数据库中搜索匹配的商品。
        
        Args:
            query (str): 搜索关键词，匹配商品标题和描述
            category (str, optional): 商品类别筛选
            price_min (float, optional): 最低价格筛选
            price_max (float, optional): 最高价格筛选
        
        Returns:
            list: 匹配的商品列表，最多返回10个结果
        """
        results = []
        
        # 遍历商品数据库进行匹配
        for product_id, info in self.product_database.items():
            match = True
            
            # 关键词匹配：检查标题和描述中是否包含关键词
            if query.lower() not in info.get('title', '').lower() and \
               query.lower() not in info.get('description', '').lower():
                match = False
            
            # 类别匹配
            if category and info.get('category') != category:
                match = False
            
            # 价格下限匹配
            if price_min and info.get('price', 0) < price_min:
                match = False
            
            # 价格上限匹配
            if price_max and info.get('price', float('inf')) > price_max:
                match = False
            
            # 添加匹配的商品到结果列表
            if match:
                results.append({
                    'product_id': product_id,
                    'title': info.get('title', ''),
                    'price': info.get('price', 0),
                    'category': info.get('category', ''),
                    'stock': info.get('stock', 0),
                    'rating': info.get('rating', 0)
                })
        
        return results[:10]  # 返回最多10个结果


class InventoryCheckTool(BaseTool):
    """
    库存查询工具
    
    查询指定商品的库存状态，包括库存数量、是否有货、仓库位置等信息。
    
    Attributes:
        name (str): 工具名称
        description (str): 工具描述
        inventory_database (dict): 库存数据库
    """
    
    name = "inventory_check"
    description = "检查商品库存状态"
    args_schema: Type[BaseModel] = InventoryCheckInput
    
    def __init__(self, inventory_database):
        """
        初始化库存查询工具
        
        Args:
            inventory_database (dict): 库存数据库，key为商品ID，value为库存信息字典
        """
        super().__init__()
        self.inventory_database = inventory_database
    
    def _run(self, product_id: str):
        """
        执行库存查询
        
        查询指定商品的库存状态。
        
        Args:
            product_id (str): 商品ID
        
        Returns:
            dict: 库存状态信息，包含stock(库存数量)、in_stock(是否有货)、warehouse(仓库位置)
        """
        if product_id in self.inventory_database:
            return {
                'product_id': product_id,
                'stock': self.inventory_database[product_id].get('stock', 0),
                'in_stock': self.inventory_database[product_id].get('stock', 0) > 0,
                'warehouse': self.inventory_database[product_id].get('warehouse', '')
            }
        
        # 商品不存在时返回默认值
        return {'product_id': product_id, 'stock': 0, 'in_stock': False, 'warehouse': '未知'}


class UserProfileTool(BaseTool):
    """
    用户画像获取工具
    
    获取指定用户的画像信息，包括历史评分、偏好类别、购买历史等。
    
    Attributes:
        name (str): 工具名称
        description (str): 工具描述
        user_profiles (dict): 用户画像数据库
    """
    
    name = "user_profile"
    description = "获取用户画像信息"
    args_schema: Type[BaseModel] = UserProfileInput
    
    def __init__(self, user_profiles):
        """
        初始化用户画像工具
        
        Args:
            user_profiles (dict): 用户画像数据库，key为用户ID，value为画像信息字典
        """
        super().__init__()
        self.user_profiles = user_profiles
    
    def _run(self, user_id: str):
        """
        执行用户画像查询
        
        获取指定用户的画像信息。
        
        Args:
            user_id (str): 用户ID
        
        Returns:
            dict: 用户画像信息，包含avg_rating、total_ratings、preferred_categories等
        """
        if user_id in self.user_profiles:
            profile = self.user_profiles[user_id]
            return {
                'user_id': user_id,
                'avg_rating': profile.get('avg_rating', 0),           # 平均评分
                'total_ratings': profile.get('total_ratings', 0),     # 评分总数
                'preferred_categories': profile.get('preferred_categories', []),  # 偏好类别
                'budget_range': profile.get('budget_range', []),      # 预算范围
                'purchase_history': profile.get('rated_items', [])[:5]  # 最近购买历史
            }
        
        # 用户不存在时返回错误信息
        return {'user_id': user_id, 'error': '用户不存在'}


class PriceComparisonTool(BaseTool):
    """
    价格比较工具
    
    比较多个商品的价格，按价格升序排列返回结果。
    
    Attributes:
        name (str): 工具名称
        description (str): 工具描述
        product_database (dict): 商品数据库
    """
    
    name = "price_comparison"
    description = "比较多个商品的价格"
    args_schema: Type[BaseModel] = None
    
    def __init__(self, product_database):
        """
        初始化价格比较工具
        
        Args:
            product_database (dict): 商品数据库
        """
        super().__init__()
        self.product_database = product_database
    
    def _run(self, product_ids: list):
        """
        执行价格比较
        
        获取多个商品的价格信息并按价格排序。
        
        Args:
            product_ids (list): 商品ID列表
        
        Returns:
            list: 按价格升序排列的商品信息列表
        """
        comparisons = []
        
        # 收集商品价格信息
        for product_id in product_ids:
            if product_id in self.product_database:
                info = self.product_database[product_id]
                comparisons.append({
                    'product_id': product_id,
                    'title': info.get('title', ''),
                    'price': info.get('price', 0),
                    'rating': info.get('rating', 0),
                    'discount': info.get('discount', 0)
                })
        
        # 按价格升序排序
        comparisons.sort(key=lambda x: x['price'])
        return comparisons

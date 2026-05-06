from langchain.tools import BaseTool
from typing import Optional, Type
from pydantic import BaseModel, Field

class ProductSearchInput(BaseModel):
    query: str = Field(description="搜索关键词")
    category: Optional[str] = Field(None, description="商品类别")
    price_min: Optional[float] = Field(None, description="最低价格")
    price_max: Optional[float] = Field(None, description="最高价格")

class InventoryCheckInput(BaseModel):
    product_id: str = Field(description="商品ID")

class UserProfileInput(BaseModel):
    user_id: str = Field(description="用户ID")

class ProductSearchTool(BaseTool):
    name = "product_search"
    description = "搜索商品，根据关键词、类别、价格范围查找商品"
    args_schema: Type[BaseModel] = ProductSearchInput
    
    def __init__(self, product_database):
        super().__init__()
        self.product_database = product_database
    
    def _run(self, query: str, category: Optional[str] = None, 
             price_min: Optional[float] = None, price_max: Optional[float] = None):
        results = []
        
        for product_id, info in self.product_database.items():
            match = True
            
            if query.lower() not in info.get('title', '').lower() and \
               query.lower() not in info.get('description', '').lower():
                match = False
            
            if category and info.get('category') != category:
                match = False
            
            if price_min and info.get('price', 0) < price_min:
                match = False
            
            if price_max and info.get('price', float('inf')) > price_max:
                match = False
            
            if match:
                results.append({
                    'product_id': product_id,
                    'title': info.get('title', ''),
                    'price': info.get('price', 0),
                    'category': info.get('category', ''),
                    'stock': info.get('stock', 0),
                    'rating': info.get('rating', 0)
                })
        
        return results[:10]

class InventoryCheckTool(BaseTool):
    name = "inventory_check"
    description = "检查商品库存状态"
    args_schema: Type[BaseModel] = InventoryCheckInput
    
    def __init__(self, inventory_database):
        super().__init__()
        self.inventory_database = inventory_database
    
    def _run(self, product_id: str):
        if product_id in self.inventory_database:
            return {
                'product_id': product_id,
                'stock': self.inventory_database[product_id].get('stock', 0),
                'in_stock': self.inventory_database[product_id].get('stock', 0) > 0,
                'warehouse': self.inventory_database[product_id].get('warehouse', '')
            }
        return {'product_id': product_id, 'stock': 0, 'in_stock': False, 'warehouse': '未知'}

class UserProfileTool(BaseTool):
    name = "user_profile"
    description = "获取用户画像信息"
    args_schema: Type[BaseModel] = UserProfileInput
    
    def __init__(self, user_profiles):
        super().__init__()
        self.user_profiles = user_profiles
    
    def _run(self, user_id: str):
        if user_id in self.user_profiles:
            profile = self.user_profiles[user_id]
            return {
                'user_id': user_id,
                'avg_rating': profile.get('avg_rating', 0),
                'total_ratings': profile.get('total_ratings', 0),
                'preferred_categories': profile.get('preferred_categories', []),
                'budget_range': profile.get('budget_range', []),
                'purchase_history': profile.get('rated_items', [])[:5]
            }
        return {'user_id': user_id, 'error': '用户不存在'}

class PriceComparisonTool(BaseTool):
    name = "price_comparison"
    description = "比较多个商品的价格"
    args_schema: Type[BaseModel] = None
    
    def __init__(self, product_database):
        super().__init__()
        self.product_database = product_database
    
    def _run(self, product_ids: list):
        comparisons = []
        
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
        
        comparisons.sort(key=lambda x: x['price'])
        return comparisons
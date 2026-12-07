import operator
from typing import Annotated, TypedDict
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite
from pydantic import BaseModel, Field

PRICES = {"苹果": 8, "香蕉": 5, "葡萄": 20, "西瓜": 30}
NAME_MAP = {"apple": "苹果", "banana": "香蕉", "grape": "葡萄", "watermelon": "西瓜"}

# 【已改为本地】原来是同学的局域网地址 http://192.168.5.29:11434
model = ChatOllama(model="qwen3.5:4b", base_url="http://127.0.0.1:11434")


class Request(BaseModel):
    fruits: list[str] = Field(description="水果清单，保留中文原名")
    budget: int = Field(description="预算金额")


parser = model.with_structured_output(Request)


def get_price(fruit):
    return PRICES.get(fruit, 0)


def check_stock(fruit):
    return fruit != "葡萄"


def total_cost(fruits, budget):
    total = sum(get_price(fruit) for fruit in fruits)
    return {"total": total, "over": total > budget}


class State(TypedDict):
    request: str
    budget: int
    cart: Annotated[list[str], operator.add]
    wishlist: list[str]
    left: dict
    sub: dict
    answer: str


class SubState(TypedDict):
    budget: int
    wishlist: list[str]
    items: Annotated[list[str], operator.add]
    stock: dict
    sub: dict


def node_01(state):
    info = parser.invoke(
        [
            (
                "system",
                "你是水果店助手。提取水果时保留中文原名，例如 苹果、香蕉、葡萄、西瓜，不要翻译成英文。",
            ),
            ("human", state["request"]),
        ]
    )
    cart = [NAME_MAP.get(fruit.lower(), fruit) for fruit in info.fruits]
    print(f"模型识别：{cart}，预算 {info.budget} 元")
    return {"cart": cart, "wishlist": cart, "budget": info.budget}


def node_l1(state):
    items = ["苹果", "香蕉"]
    cost = total_cost(items, state["budget"])
    left = {
        "name": "左线基础清单",
        "items": items,
        "total": cost["total"],
        "over": cost["over"],
    }
    print(f"左线基础清单：{items}，共 {cost['total']} 元")
    return {"left": left}


def node_r1(state):
    items = list(state["wishlist"])
    stock = {fruit: check_stock(fruit) for fruit in items}
    print(f"子图查库存：{stock}")
    return {"items": items, "stock": stock}


def node_r2(state):
    items = [fruit for fruit in state["items"] if state["stock"][fruit]]
    if len(items) < len(state["items"]):
        items.append("西瓜")
    cost = total_cost(items, state["budget"])
    print(f"覆写前子图清单：{state['items']}")
    print(f"覆写后子图清单：{items}，共 {cost['total']} 元")
    return {
        "sub": {
            "name": "子图换货",
            "items": items,
            "total": cost["total"],
            "over": cost["over"],
        },
        "items": Overwrite(items),
    }


def node_02(state):
    left = state["left"]
    sub = state["sub"]
    print(
        f"比价：子图 {sub['total']} 元（超预算={sub['over']}），"
        f"左线 {left['total']} 元（超预算={left['over']}）"
    )
    if not sub["over"]:
        winner = sub
        print("主图选择：子图换货（预算够，买西瓜）")
    elif not left["over"]:
        winner = left
        print("主图选择：左线基础（子图超预算，只买苹果香蕉）")
    else:
        winner = sub if sub["total"] <= left["total"] else left

    print(f"覆写前主图购物车：{state['cart']}（{len(state['cart'])} 件）")
    print(f"覆写后主图购物车：{winner['items']}（{len(winner['items'])} 件）")
    answer = f"最终买{winner['items']}，共 {winner['total']} 元"
    if winner["over"]:
        answer += "，预算不够"
    return {"answer": answer, "cart": Overwrite(winner["items"])}


sub_builder = StateGraph(SubState)
sub_builder.add_node("node_r1", node_r1)
sub_builder.add_node("node_r2", node_r2)
sub_builder.add_edge(START, "node_r1")
sub_builder.add_edge("node_r1", "node_r2")
sub_builder.add_edge("node_r2", END)
sub_graph = sub_builder.compile()

builder = StateGraph(State)
builder.add_node("node_01", node_01)
builder.add_node("node_l1", node_l1)
builder.add_node("sub_graph", sub_graph)
builder.add_node("node_02", node_02)
builder.add_edge(START, "node_01")
builder.add_edge("node_01", "node_l1")
builder.add_edge("node_01", "sub_graph")
builder.add_edge("node_l1", "node_02")
builder.add_edge("sub_graph", "node_02")
builder.add_edge("node_02", END)

graph = builder.compile()

for request in [
    "我想买苹果、香蕉、葡萄，预算50元",
    "我想买苹果、香蕉、葡萄，预算30元",
]:
    print("=" * 50)
    print(f"用户：{request}")
    result = graph.invoke(
        {
            "request": request,
            "budget": 0,
            "cart": [],
            "wishlist": [],
            "left": {},
            "sub": {},
            "answer": "",
        }
    )
    print(result["answer"])
    print("最终购物车：", result["cart"])

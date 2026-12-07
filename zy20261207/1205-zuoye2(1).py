# -*- coding: utf-8 -*-
"""
作业二：用 LangGraph 开发 SQL 查询工具
=====================================
参考课件第 10 节的流程图，用 8 个节点 + 条件边把流程串起来：
    用户问题 → 意图/权限校验 → Schema 检索 → SQL 生成 → 多层 SQL 校验
                                                 ↑           │ 通过
                                                 │ 失败      ↓
                                                 └──── EXPLAIN + 执行
                                                              │
                                                   结果校验 ←─┘
                                                    │ 空/异常、失败 → 回 SQL 生成重试
                                                    ↓ 正常
                                              自然语言回答
表和字段都是运行时从你自己的库里读出来的，所以换任何库都能用（不用改表名）。
只依赖 langgraph + langchain_ollama；pymysql 可选（装了才连 MySQL，没装就用本地演示库）。
运行：
    python 1205-zuoye2.py
"""
import re
import sqlite3
from typing import TypedDict
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

# ============================================================================
# 0. 你自己的模型 + 你自己的数据库（改这里就行）
# ============================================================================
# 【已改为本地】原来是同学的局域网地址 http://192.168.5.29:11434
llm = ChatOllama(model="qwen3.5:4b", base_url="http://127.0.0.1:11434")

# 本机 MySQL 候选配置：按顺序逐个尝试，连上哪个用哪个
#   - Docker 跑的 mysql8（映射到 13306，密码 da123456）
#   - 本机直接装的 MySQL（3306，密码 root / 123456）
# 都没有也没关系，会自动退回本地演示库 demo.db
MYSQL_CANDIDATES = [
    {"host": "127.0.0.1", "port": 13306, "user": "root", "password": "da123456", "database": "langgraph_demo"},
    {"host": "127.0.0.1", "port": 3306, "user": "root", "password": "da123456", "database": "langgraph_demo"},
    {"host": "127.0.0.1", "port": 3306, "user": "root", "password": "root", "database": "langgraph_demo"},
    {"host": "127.0.0.1", "port": 3306, "user": "root", "password": "123456", "database": "langgraph_demo"},
]

MAX_RETRY = 3  # 一个问题最多生成几次 SQL


def make_demo_db():
    """连不上 MySQL 时，用 SQLite 建一个和 langgraph_demo 一样的小库，保证流程能跑通"""
    connection = sqlite3.connect("demo.db")
    connection.executescript("""
        DROP TABLE IF EXISTS employees;
        DROP TABLE IF EXISTS departments;
        CREATE TABLE departments (dept_no TEXT PRIMARY KEY, dept_name TEXT NOT NULL);
        CREATE TABLE employees (
            emp_no INT PRIMARY KEY, name TEXT NOT NULL, gender TEXT NOT NULL,
            hire_date TEXT NOT NULL, dept_no TEXT, salary INT
        );
        INSERT INTO departments VALUES
            ('d001', '研发部'), ('d002', '市场部'), ('d003', '财务部'), ('d004', '人力资源部');
        INSERT INTO employees VALUES
            (10001, '张伟', 'M', '1986-06-26', 'd001', 62000),
            (10002, '李芳', 'F', '1987-11-21', 'd002', 58000),
            (10003, '王娜', 'F', '1986-08-28', 'd003', 66000),
            (10004, '刘强', 'M', '1987-12-01', 'd001', 72000),
            (10005, '陈静', 'F', '1989-09-12', 'd002', 54000),
            (10006, '杨敏', 'F', '1989-05-02', 'd003', 61000),
            (10007, '赵磊', 'M', '1989-02-10', 'd001', 88000),
            (10008, '黄洋', 'M', '1994-04-21', 'd004', 50000),
            (10009, '周秀', 'F', '1985-02-18', 'd002', 47000),
            (10010, '吴霞', 'F', '1989-11-28', 'd004', 53000),
            (10011, '徐军', 'M', '1990-01-22', 'd001', 70000),
            (10012, '孙丽', 'F', '1987-09-14', 'd002', 59000);
    """)
    connection.commit()
    connection.close()
    print("演示库 demo.db 已建好（表 employees / departments）")


def connect_db():
    """优先连本机 MySQL（多个候选逐个试）；都不行就用本地演示库"""
    try:
        import pymysql
    except ImportError:
        print("没装 pymysql（pip install pymysql），改用本地演示库")
        make_demo_db()
        return sqlite3.connect("demo.db"), "sqlite"

    for cfg in MYSQL_CANDIDATES:
        try:
            connection = pymysql.connect(
                host=cfg["host"], port=cfg["port"], user=cfg["user"],
                password=cfg["password"], database=cfg["database"],
                charset="utf8mb4", connect_timeout=3,
            )
            print("已连接 MySQL：%s@%s:%s/%s" % (cfg["user"], cfg["host"], cfg["port"], cfg["database"]))
            return connection, "mysql"
        except Exception as error:
            print("连不上 127.0.0.1:%s（%s）" % (cfg["port"], str(error)[:80]))
            continue

    print("所有本地 MySQL 配置都连不上，改用本地演示库 demo.db")
    make_demo_db()
    return sqlite3.connect("demo.db"), "sqlite"


conn, dialect = connect_db()   # 全局只连一次


def query(sql):
    """执行一条 SQL，返回 (列名, 数据行)"""
    cursor = conn.cursor()
    cursor.execute(sql)
    rows = cursor.fetchall()
    columns = [item[0] for item in (cursor.description or [])]
    return columns, rows


def all_tables():
    """库里现在有哪些表"""
    if dialect == "mysql":
        _, rows = query("SHOW TABLES")
    else:
        _, rows = query("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
    return [row[0] for row in rows]


_COLUMNS = {}          # 字段名的缓存，{表名: [字段...]}


def columns_of(table):
    """某张表有哪些字段（顺便缓存一下，省得反复查）"""
    if table not in _COLUMNS:
        try:
            _COLUMNS[table] = query("SELECT * FROM %s LIMIT 1" % table)[0]
        except Exception:
            _COLUMNS[table] = []
    return _COLUMNS[table]


def row_count(table):
    """这张表有多少行（用来挑一张表做演示）"""
    try:
        return int(query("SELECT COUNT(*) FROM %s" % table)[1][0][0])
    except Exception:
        return 0


ALLOWED = all_tables()          # 允许查的表 = 库里真实存在的表，其他表一律拒绝
if not ALLOWED:
    raise SystemExit("这个库里一张表都没有，先建表再跑")

MAIN_TABLE = max(ALLOWED, key=row_count)     # 行数最多的那张表，演示就用它
print("库里的表：%s，演示用：%s" % (ALLOWED, MAIN_TABLE))


def explain_sql(sql):
    """SQLite 的执行计划用 EXPLAIN QUERY PLAN，MySQL 用 EXPLAIN"""
    return ("EXPLAIN QUERY PLAN " if dialect == "sqlite" else "EXPLAIN ") + sql


# ============================================================================
# 1. 图的状态：所有节点共享这个字典，每个节点只改自己负责的字段
# ============================================================================
class State(TypedDict, total=False):
    question: str      # 用户问题
    ok: bool           # 意图/权限校验是否通过
    tables: list       # Schema 检索挑出来的表
    schema: str        # 表结构（喂给大模型）
    sql: str           # 生成的 SQL
    errors: list       # 校验没通过的原因（会喂回 SQL 生成）
    retry: int         # 已经生成过几次 SQL
    result: str        # 查询结果
    rows: int          # 查到几行
    error: str         # 执行报错信息
    result_ok: bool    # 结果是否正常
    answer: str        # 最终回答


# ============================================================================
# 2. 小工具函数
# ============================================================================
def clean_sql(text):
    """把大模型返回的内容清理成一条干净的 SQL"""
    text = text.strip()
    if "```" in text:                       # 去掉 ```sql ... ``` 代码块
        text = text.split("```")[1]
        if text.lower().startswith("sql"):
            text = text[3:]
    if "select" in text.lower():            # 从第一个 select 开始截
        text = text[text.lower().index("select"):]
    return text.split(";")[0].strip()       # 只要第一条语句


def demo_sql(question):
    """没有大模型时的兜底：按问题里的简单线索拼一条 SQL，只为把流程跑通"""
    table = MAIN_TABLE
    fields = ", ".join(columns_of(table)[:4])
    matched = re.search(r"(\w+)\s*等于\s*'([^']*)'", question)
    if matched:
        return "SELECT %s FROM %s WHERE %s = '%s' LIMIT 10" % (
            fields, table, matched.group(1), matched.group(2))
    if "多少" in question or "几条" in question:
        return "SELECT COUNT(*) AS total FROM %s" % table
    return "SELECT %s FROM %s LIMIT 5" % (fields, table)


def table_info(tables):
    """拼出每张表的字段名和几行示例数据，喂给大模型看"""
    text = ""
    for table in tables:
        try:
            _, rows = query("SELECT * FROM %s LIMIT 3" % table)
        except Exception:
            continue                        # 查不了这张表就跳过，别让流程崩掉
        text += "表 %s\n字段：%s\n示例数据：%s\n\n" % (table, "、".join(columns_of(table)), rows)
    return text


# ============================================================================
# 3. 八个节点，每个节点就是一个函数：收 state，返回要更新的字段
# ============================================================================
def user_question(state):
    """图里的第一个框：其实就是入口，这里把问题打印出来"""
    question = state["question"].strip()
    print("\n" + "=" * 60)
    print("【用户问题】" + question)
    return {"question": question}


def check_intent(state):
    """意图/权限校验：只让只读查询过去，改数据的、敏感的直接拒绝"""
    question = state["question"]
    print("【意图/权限校验】开始判断")
    for word in ["删除", "删掉", "更新", "修改", "插入", "新增", "清空",
                 "drop", "delete", "update", "insert", "truncate", "alter"]:
        if word in question.lower():
            print("    拒绝：出现了写操作「%s」" % word)
            return {"ok": False, "answer": "抱歉，我只能查询，不会执行「%s」这种改数据的操作。" % word}
    for word in ["密码", "身份证", "手机号"]:
        if word in question:
            print("    拒绝：涉及敏感字段「%s」" % word)
            return {"ok": False, "answer": "抱歉，这个问题涉及敏感信息，没有权限查询。"}
    print("    通过：是只读查询")
    return {"ok": True}


def search_schema(state):
    """Schema 检索：问题里提到的表/字段优先，没提到就把前几张表都给模型"""
    question = state["question"].lower()
    picked = [table for table in ALLOWED
              if table.lower() in question
              or any(str(c).lower() in question for c in columns_of(table))]
    if not picked:                          # 没提到具体表，就把前 3 张表给它
        picked = ALLOWED[:3]
    print("【Schema 检索】命中表：%s" % picked)
    return {"tables": picked, "schema": table_info(picked)}


def make_sql(state):
    """SQL 生成：让大模型写 SQL，把上一轮没通过的原因也带上"""
    retry = state.get("retry", 0) + 1
    last_errors = "；".join(state.get("errors") or []) or "无"
    # 拿第一张表的字段拼个示例，让模型知道"要写字段名 + 带 LIMIT"这个格式
    example_table = (state.get("tables") or ALLOWED)[0]
    example_fields = ", ".join(columns_of(example_table)[:3])
    example = ""
    if example_fields:
        example = "示例：\n问题：列出 %s 的前 3 条记录\nSQL：SELECT %s FROM %s LIMIT 3\n" % (
            example_table, example_fields, example_table)
    prompt = """你是一个 %s 数据库的 SQL 专家，请根据问题写一条查询 SQL。
要求：只能写 SELECT；不要用 SELECT *，要把字段名写出来；必须带 LIMIT；只能用下面给的表和字段。
日期存成字符串时，按年份筛可以用 LIKE，例如 日期字段 LIKE '2024%%'。
可用表结构：
%s
%s
上次没通过的原因（第一次是"无"）：%s
问题：%s
只输出 SQL，不要解释。
/no_think
""" % (dialect, state["schema"], example, last_errors, state["question"])
    # 最后那行 /no_think 是给 qwen3 系列用的：它默认先"思考"，不加这句有时只返回思考内容，
    # content 是空的。换成别的模型这句也没影响，删掉也行。
    print("【SQL 生成】第 %d 次" % retry)
    try:
        reply = llm.invoke(prompt)
        # 有些会"思考"的模型把内容放在 thinking 里，这里兜一下，免得拿到空字符串
        text = reply.content or str(reply.additional_kwargs.get("thinking", ""))
        sql = clean_sql(text)
        if not sql:
            raise ValueError("模型没有返回 SQL")
    except Exception as error:
        print("    大模型用不了（%s），改用内置规则生成" % error)
        sql = demo_sql(state["question"])
    print("    " + sql)
    # 新一轮开始，把上一轮的执行结果清掉
    return {"sql": sql, "retry": retry, "errors": [], "error": "",
            "result": "", "rows": 0, "result_ok": False}


def check_sql(state):
    """多层 SQL 校验：4 层简单检查，不通过就把原因写进 errors"""
    sql = state["sql"]
    low = sql.lower()
    errors = []
    print("【多层 SQL 校验】")
    # 第 1 层：必须是单条 SELECT 语句
    if not low.startswith("select"):
        errors.append("第1层：不是 SELECT 语句")
    if ";" in sql.rstrip(";"):
        errors.append("第1层：只能写一条语句")
    # 第 2 层：语法对不对，直接让数据库 EXPLAIN 试一下
    if not errors:
        try:
            query(explain_sql(sql))
        except Exception as error:
            errors.append("第2层：SQL 语法错误（%s）" % str(error)[:80])
    # 第 3 层：安全，不许出现写操作和注释
    for word in ["insert", "update", "delete", "drop", "alter", "truncate", "--", "/*"]:
        if word in low:
            errors.append("第3层：出现了危险内容 %s" % word)
    # 第 4 层：权限和规范
    if re.search(r"select\s+(distinct\s+)?(\w+\.)?\*", low):
        errors.append("第4层：不要用 SELECT *，请把字段名写出来")
    for table in re.findall(r"(?:from|join)\s+([a-z_]\w*)", low):
        if table not in ALLOWED:
            errors.append("第4层：表 %s 不在允许范围内" % table)
    # 没写 LIMIT 就自动补一个，省得来回重试
    if not errors and not re.search(r"\blimit\b", low):
        sql = sql + " LIMIT 10"
        print("    没写 LIMIT，自动补上 LIMIT 10")
    if errors:
        print("    不通过：")
        for item in errors:
            print("    - " + item)
        return {"errors": errors}
    print("    通过：SELECT / 语法 / 安全 / 权限与规范")
    return {"sql": sql, "errors": []}


def explain_run(state):
    """EXPLAIN + 执行：先看执行计划，再真正跑 SQL"""
    sql = state["sql"]
    print("【EXPLAIN + 执行】")
    try:
        _, plan = query(explain_sql(sql))
        print("    执行计划：%s" % (str(plan)[:160],))
    except Exception as error:
        print("    执行计划取不到：%s" % error)
    try:
        _, rows = query(sql)
    except Exception as error:
        print("    执行失败：%s" % error)
        return {"result": "", "rows": 0, "error": str(error)}
    print("    查到 %d 行：%s" % (len(rows), str(rows)[:200]))
    return {"result": str(rows)[:1000], "rows": len(rows), "error": ""}


def check_result(state):
    """结果校验：报错、查不到数据，都算异常，要回到 SQL 生成重写"""
    print("【结果校验】")
    if state.get("error"):
        print("    失败：" + state["error"])
        return {"result_ok": False, "errors": ["上一次执行报错：" + state["error"]]}
    if state.get("rows", 0) == 0:
        print("    空/异常：没查到数据")
        return {"result_ok": False, "errors": ["上一次查询结果为空，换个条件再写"]}
    print("    正常，查到数据了")
    return {"result_ok": True}


def answer(state):
    """自然语言回答：把结果用中文讲清楚"""
    print("【自然语言回答】")
    if state.get("ok") is False:                       # 意图/权限校验被拒
        text = state.get("answer") or "抱歉，这个问题不能查。"
    elif state.get("result_ok"):                       # 查到了，让大模型总结
        prompt = """根据查询结果回答用户的问题，用中文，不要编造结果里没有的内容。
问题：%s
SQL：%s
结果：%s
""" % (state["question"], state["sql"], state.get("result") or "")
        try:
            text = llm.invoke(prompt).content.strip()
        except Exception:
            text = "查询结果是：\n" + (state.get("result") or "")
    else:                                              # 重试用完了还没成功
        reasons = "；".join(state.get("errors") or []) or "原因不明"
        text = "试了 %d 次也没拿到有效结果（%s），可以换个问法再试试。" % (state.get("retry", 0), reasons)
    print("    " + text)
    return {"answer": text}


# ============================================================================
# 4. 条件边的判断函数：返回下一步要去的节点名
# ============================================================================
def after_intent(state):
    """通过了就往下走，没通过直接结束"""
    return "schema_retrieval" if state.get("ok") else END


def after_check_sql(state):
    """校验通过就去执行；没通过就回 SQL 生成，超过次数就收尾"""
    if not state.get("errors"):
        return "explain_run"
    if state.get("retry", 0) >= MAX_RETRY:
        print("    已经试了 %d 次，不再重试" % MAX_RETRY)
        return "answer"
    return "make_sql"


def after_check_result(state):
    """结果正常就去回答；空/异常就回 SQL 生成"""
    if state.get("result_ok"):
        return "answer"
    if state.get("retry", 0) >= MAX_RETRY:
        print("    已经试了 %d 次，不再重试" % MAX_RETRY)
        return "answer"
    return "make_sql"


# ============================================================================
# 5. 把节点和边拼成图
# ============================================================================
def build_graph():
    builder = StateGraph(State)
    builder.add_node("用户问题", user_question)
    builder.add_node("意图/权限校验", check_intent)
    builder.add_node("Schema 检索", search_schema)
    builder.add_node("SQL 生成", make_sql)
    builder.add_node("多层 SQL 校验", check_sql)
    builder.add_node("EXPLAIN + 执行", explain_run)
    builder.add_node("结果校验", check_result)
    builder.add_node("自然语言回答", answer)

    builder.add_edge(START, "用户问题")
    builder.add_edge("用户问题", "意图/权限校验")
    builder.add_conditional_edges("意图/权限校验", after_intent,
                                  {"schema_retrieval": "Schema 检索", END: END})
    builder.add_edge("Schema 检索", "SQL 生成")
    builder.add_edge("SQL 生成", "多层 SQL 校验")
    builder.add_conditional_edges("多层 SQL 校验", after_check_sql,
                                  {"explain_run": "EXPLAIN + 执行",
                                   "make_sql": "SQL 生成",
                                   "answer": "自然语言回答"})
    builder.add_edge("EXPLAIN + 执行", "结果校验")
    builder.add_conditional_edges("结果校验", after_check_result,
                                  {"answer": "自然语言回答", "make_sql": "SQL 生成"})
    builder.add_edge("自然语言回答", END)
    return builder.compile()


# ============================================================================
# 6. 运行
# ============================================================================
def demo_questions():
    """按库里的表自动生成几个演示问题，换成任何库都能用"""
    table = MAIN_TABLE
    fields = columns_of(table)
    if fields:
        text_field = next((f for f in fields if not str(f).lower().endswith("id")), fields[-1])
    else:
        text_field = "id"
    return [
        "%s 表里有多少条数据？" % table,
        "列出 %s 表的前 5 条记录" % table,
        "%s 表中 %s 等于 '不存在的值' 的记录" % (table, text_field),  # 演示：查不到 → 重试 → 兜底
        "把 %s 表的数据全部删掉" % table,                              # 演示：意图/权限校验直接拒绝
    ]


if __name__ == "__main__":
    app = build_graph()
    try:  # 把图画出来，需要联网访问 mermaid.ink，没网就跳过
        app.get_graph().draw_mermaid_png(output_file_path="sql_graph.png")
        print("流程图已保存：sql_graph.png")
    except Exception:
        print("（画流程图需要联网，跳过）")

    for question in demo_questions():
        result = app.invoke({"question": question, "retry": 0, "errors": [], "ok": True, "result_ok": False})
        print("\n>>> 最终回答：" + result.get("answer", ""))

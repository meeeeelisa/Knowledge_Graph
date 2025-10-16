# Step 1: 讀取 Markdown 檔案內容
with open("required_person.md", "r", encoding="utf-8") as f:
    markdown_text = f.read()

# Step 2: 使用 text-embedding-3-large 將 Markdown 和節點內容轉為向量
from openai import OpenAI
from neo4j import GraphDatabase
import numpy as np

# 設定：是否使用真實 API（False 時使用模擬向量進行測試）
USE_REAL_API = False  # 改為 True 使用真實 API

client = OpenAI(
    api_key="c73240559f614d469531b907f4589d35",
    base_url="https://api.aimlapi.com",
)

def get_embedding(text):
    """取得文本的嵌入向量"""
    if USE_REAL_API:
        response = client.embeddings.create(
            model="text-embedding-3-large",
            input=text
        )
        return response.data[0].embedding
    else:
        # 使用模擬向量進行測試（3072維度）
        np.random.seed(hash(text) % 2**32)
        return np.random.rand(3072).tolist()

# 為 Markdown 內容產生嵌入向量
markdown_embedding = get_embedding(markdown_text)
print(f"Markdown 嵌入向量維度: {len(markdown_embedding)}")
if not USE_REAL_API:
    print("⚠️  目前使用模擬向量（USE_REAL_API=False）")

# 定義 Neo4j 節點及其描述
neo4j_nodes = {
    "reqPersons": "reqPersons: Required persons for the task",
    "personCategory": "personCategory: Category of the person with personCategoryCode",
    "personSkill": "personSkill: Skills required for the person",
    "trade": "trade: Trade or occupation of the person",
    "estimatedTime": "estimatedTime: Estimated time with unit of measure and value"
}

# 為每個 Neo4j 節點產生嵌入向量
node_embeddings = {}
for node_name, node_desc in neo4j_nodes.items():
    node_embeddings[node_name] = get_embedding(node_desc)
    print(f"{node_name} 嵌入向量已產生")

# Step 3: 連接 Neo4j 並將向量存入資料庫
uri = "bolt://localhost:7687"
user = "neo4j"
password = "12345678"
driver = GraphDatabase.driver(uri, auth=(user, password))
print(f"正在連接 Neo4j: {uri}")

def create_vector_index(tx):
    """建立向量索引（如果不存在）"""
    tx.run("""
        CREATE VECTOR INDEX node_embedding_index IF NOT EXISTS
        FOR (n:XSDNode) ON (n.embedding)
        OPTIONS {
            indexConfig: {
                `vector.dimensions`: 3072,
                `vector.similarity_function`: 'cosine'
            }
        }
    """)

def store_node_embedding(tx, node_name, node_desc, embedding):
    """將節點及其嵌入向量存入 Neo4j"""
    tx.run("""
        MERGE (n:XSDNode {name: $name})
        SET n.description = $desc,
            n.embedding = $embedding
    """, name=node_name, desc=node_desc, embedding=embedding)

# 建立索引並存入節點向量
with driver.session() as session:
    session.execute_write(create_vector_index)
    print("向量索引已建立")
    
    for node_name, embedding in node_embeddings.items():
        session.execute_write(
            store_node_embedding, 
            node_name, 
            neo4j_nodes[node_name], 
            embedding
        )
        print(f"{node_name} 已存入 Neo4j")

# Step 4: 使用 Markdown 向量查詢最相似的節點
def query_similar_nodes(tx, embedding, top_k=5):
    """查詢最相似的節點"""
    result = tx.run("""
        CALL db.index.vector.queryNodes('node_embedding_index', $k, $vector)
        YIELD node, score
        RETURN node.name AS name, node.description AS description, score
        ORDER BY score DESC
    """, vector=embedding, k=top_k)
    return result.data()

with driver.session() as session:
    similar_nodes = session.execute_read(query_similar_nodes, markdown_embedding, 5)
    print("\n最相似的節點:")
    for i, node in enumerate(similar_nodes, 1):
        print(f"{i}. {node['name']} (相似度: {node['score']:.4f})")
        print(f"   描述: {node['description']}\n")

driver.close()

# Step 5: 計算 cosine similarity (可選，用於驗證)
def cosine_similarity(a, b):
    """計算兩個向量的餘弦相似度"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

print("與各節點的相似度 (Python 計算):")
for node_name, node_embedding in node_embeddings.items():
    similarity = cosine_similarity(markdown_embedding, node_embedding)
    print(f"{node_name}: {similarity:.4f}")

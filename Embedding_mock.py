# 使用模擬向量測試 Neo4j 向量搜尋流程
# 當 API 額度恢復後，可以切換回真實的 embedding

import numpy as np
from neo4j import GraphDatabase

# 模擬 text-embedding-3-large 的向量維度
EMBEDDING_DIM = 3072

def generate_mock_embedding(text):
    """生成模擬的嵌入向量（基於文本的簡單 hash）"""
    # 使用文本的 hash 作為種子，確保相同文本產生相同向量
    np.random.seed(hash(text) % (2**32))
    # 生成隨機向量並正規化
    vector = np.random.randn(EMBEDDING_DIM)
    vector = vector / np.linalg.norm(vector)  # 正規化
    return vector.tolist()

def cosine_similarity(a, b):
    """計算兩個向量的餘弦相似度"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Step 1: 讀取 Markdown 檔案內容
print("=" * 60)
print("Step 1: 讀取 Markdown 檔案")
print("=" * 60)
with open("required_person.md", "r", encoding="utf-8") as f:
    markdown_text = f.read()
print(f"Markdown 內容長度: {len(markdown_text)} 字元")
print(f"內容預覽: {markdown_text[:100]}...")
print()

# Step 2: 產生模擬嵌入向量
print("=" * 60)
print("Step 2: 產生模擬嵌入向量")
print("=" * 60)
markdown_embedding = generate_mock_embedding(markdown_text)
print(f"✓ Markdown 嵌入向量維度: {len(markdown_embedding)}")

# 定義 Neo4j 節點及其描述
neo4j_nodes = {
    "reqPersons": "reqPersons: Required persons for the task",
    "personCategory": "personCategory: Category of the person with personCategoryCode",
    "personSkill": "personSkill: Skills required for the person",
    "trade": "trade: Trade or occupation of the person",
    "estimatedTime": "estimatedTime: Estimated time with unit of measure and value"
}

# 為每個節點產生模擬嵌入向量
node_embeddings = {}
for node_name, node_desc in neo4j_nodes.items():
    node_embeddings[node_name] = generate_mock_embedding(node_desc)
    print(f"✓ {node_name} 嵌入向量已產生")
print()

# Step 3: 計算相似度（在存入 Neo4j 前先用 Python 驗證）
print("=" * 60)
print("Step 3: 計算向量相似度 (Python)")
print("=" * 60)
similarities = []
for node_name, node_embedding in node_embeddings.items():
    similarity = cosine_similarity(markdown_embedding, node_embedding)
    similarities.append((node_name, similarity))
    print(f"{node_name}: {similarity:.4f}")

# 排序找出最相似的節點
similarities.sort(key=lambda x: x[1], reverse=True)
print(f"\n最相似的節點: {similarities[0][0]} (相似度: {similarities[0][1]:.4f})")
print()

# Step 4: 連接 Neo4j 並存入向量
print("=" * 60)
print("Step 4: 連接 Neo4j 並存入向量")
print("=" * 60)
uri = "bolt://localhost:7687"
user = "neo4j"
password = "12345678"

try:
    driver = GraphDatabase.driver(uri, auth=(user, password))
    print(f"✓ 已連接 Neo4j: {uri}")
    
    def create_vector_index(tx):
        """建立向量索引"""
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
        print("✓ 向量索引已建立")
        
        for node_name, embedding in node_embeddings.items():
            session.execute_write(
                store_node_embedding, 
                node_name, 
                neo4j_nodes[node_name], 
                embedding
            )
            print(f"✓ {node_name} 已存入 Neo4j")
    print()
    
    # Step 5: 使用 Neo4j 向量搜尋查詢最相似的節點
    print("=" * 60)
    print("Step 5: 使用 Neo4j 向量搜尋")
    print("=" * 60)
    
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
        print("Neo4j 查詢結果:")
        for i, node in enumerate(similar_nodes, 1):
            print(f"{i}. {node['name']} (相似度: {node['score']:.4f})")
            print(f"   描述: {node['description']}")
    print()
    
    # Step 6: 找到目標節點後，查詢其子樹
    print("=" * 60)
    print("Step 6: 查詢目標節點的子樹")
    print("=" * 60)
    target_node = similar_nodes[0]['name']
    print(f"目標節點: {target_node}")
    
    def query_children(tx, node_name):
        """查詢節點的子節點"""
        result = tx.run("""
            MATCH (parent:XSDNode {name: $name})-[r]->(child:XSDNode)
            RETURN child.name AS child_name, type(r) AS relationship
        """, name=node_name)
        return result.data()
    
    with driver.session() as session:
        children = session.execute_read(query_children, target_node)
        if children:
            print(f"\n{target_node} 的子節點:")
            for child in children:
                print(f"  - {child['child_name']} (關係: {child['relationship']})")
        else:
            print(f"\n提示: {target_node} 目前沒有子節點關係")
            print("建議: 執行 main.py 來建立完整的 XSD 知識圖譜結構")
    print()
    
    driver.close()
    print("=" * 60)
    print("✓ 測試完成！")
    print("=" * 60)
    print("\n下一步:")
    print("1. 等 API 額度恢復後，在 embeding.py 中使用真實的 embedding")
    print("2. 執行 main.py 建立完整的 XSD 知識圖譜")
    print("3. 將 reqPersons 與其子節點(personCategory, trade, estimatedTime)建立關係")
    
except Exception as e:
    print(f"錯誤: {e}")
    print("\n請確認:")
    print("1. Neo4j 是否正在運行？")
    print("2. 密碼是否正確？")
    print("3. Neo4j 版本是否支援向量索引？(需要 5.11+ 版本)")

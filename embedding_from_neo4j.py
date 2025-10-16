# 從 Neo4j 抓取節點並進行向量搜尋
# 正確的流程：先執行 main.py 建立知識圖譜，再執行此程式

from sentence_transformers import SentenceTransformer
from neo4j import GraphDatabase
import numpy as np

# Step 1: 載入本地 Embedding 模型
print("=" * 60)
print("Step 1: 載入本地 Embedding 模型")
print("=" * 60)
print("正在載入模型...")

model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
EMBEDDING_DIM = 384

print(f"✓ 模型已載入: paraphrase-multilingual-MiniLM-L12-v2")
print(f"✓ 嵌入向量維度: {EMBEDDING_DIM}")
print()

def get_embedding(text):
    """取得文本的嵌入向量"""
    embedding = model.encode(text, convert_to_numpy=True)
    return embedding.tolist()

def cosine_similarity(a, b):
    """計算兩個向量的餘弦相似度"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Step 2: 連接 Neo4j
print("=" * 60)
print("Step 2: 連接 Neo4j")
print("=" * 60)
uri = "bolt://localhost:7687"
user = "neo4j"
password = "12345678"

try:
    driver = GraphDatabase.driver(uri, auth=(user, password))
    print(f"✓ 已連接 Neo4j: {uri}")
    print()
    
    # Step 3: 從 Neo4j 抓取所有 SchemaElement 節點
    print("=" * 60)
    print("Step 3: 從 Neo4j 抓取所有節點")
    print("=" * 60)
    
    def fetch_all_nodes(tx):
        """抓取所有 SchemaElement 節點"""
        result = tx.run("""
            MATCH (n:SchemaElement)
            RETURN n.name AS name
            ORDER BY n.name
        """)
        return [record["name"] for record in result]
    
    with driver.session() as session:
        node_names = session.execute_read(fetch_all_nodes)
    
    if not node_names:
        print("警告: Neo4j 中沒有找到任何 SchemaElement 節點！")
        driver.close()
        exit(1)
    
    print(f"✓ 找到 {len(node_names)} 個節點")
    print(f"節點範例: {node_names[:10]}")
    
    # 處理所有節點
    nodes_to_process = node_names
    print(f"✓ 將處理所有 {len(nodes_to_process)} 個節點")
    print()
    
    # Step 4: 讀取 markdown 資料夾中的所有 Markdown 檔案
    print("=" * 60)
    print("Step 4: 讀取 markdown 資料夾中的 Markdown 檔案")
    print("=" * 60)
    
    import os
    import glob
    
    markdown_dir = "markdown"
    markdown_files = glob.glob(os.path.join(markdown_dir, "*.md"))
    markdown_files.sort()  # 排序檔案
    
    if not markdown_files:
        print(f"⚠️  警告: 在 {markdown_dir} 資料夾中找不到 Markdown 檔案！")
        driver.close()
        exit(1)
    
    print(f"✓ 找到 {len(markdown_files)} 個 Markdown 檔案:")
    markdown_contents = {}
    for md_file in markdown_files:
        filename = os.path.basename(md_file)
        with open(md_file, "r", encoding="utf-8") as f:
            content = f.read()
        markdown_contents[filename] = content
        print(f"  - {filename} ({len(content)} 字元)")
    print()
    
    # Step 5: 產生嵌入向量
    print("=" * 60)
    print("Step 5: 為 Markdown 檔案產生嵌入向量")
    print("=" * 60)
    
    # 為每個 Markdown 檔案產生嵌入向量
    markdown_embeddings = {}
    for filename, content in markdown_contents.items():
        embedding = get_embedding(content)
        markdown_embeddings[filename] = embedding
        print(f"✓ {filename} 嵌入向量已產生 (維度: {len(embedding)})")
    print()
    
    print("=" * 60)
    print("Step 6: 為 Neo4j 節點產生嵌入向量")
    print("=" * 60)
    
    # 為每個 Neo4j 節點產生嵌入
    node_embeddings = {}
    for i, node_name in enumerate(nodes_to_process, 1):
        # 使用節點名稱作為描述文本
        # 可以根據需要增強描述（例如：從 Neo4j 抓取節點的完整屬性）
        node_desc = f"{node_name}: XSD schema element from the document structure"
        node_embeddings[node_name] = get_embedding(node_desc)
        if i % 10 == 0:
            print(f"✓ 已處理 {i}/{len(nodes_to_process)} 個節點...")
    
    print(f"共產生 {len(node_embeddings)} 個節點的嵌入向量")
    print()
    
    # Step 6: 計算相似度 (每個 Markdown 檔案)
    print("=" * 60)
    print("Step 6: 計算向量相似度")
    print("=" * 60)
    
    all_similarities = {}
    for filename, md_embedding in markdown_embeddings.items():
        similarities = []
        for node_name, node_embedding in node_embeddings.items():
            similarity = cosine_similarity(md_embedding, node_embedding)
            similarities.append((node_name, similarity))
        
        # 排序找出最相似的節點
        similarities.sort(key=lambda x: x[1], reverse=True)
        all_similarities[filename] = similarities
        
        print(f"\n{filename} 的前 3 個最相似節點:")
        for i, (node_name, score) in enumerate(similarities[:3], 1):
            print(f"  {i}. {node_name}: {score:.4f}")
    
    print()
    
    # Step 7: 將嵌入向量存入 Neo4j
    print("=" * 60)
    print("Step 7: 將嵌入向量存入 Neo4j")
    print("=" * 60)
    
    def create_vector_index(tx):
        """建立向量索引"""
        try:
            tx.run("DROP INDEX schema_embedding_index IF EXISTS")
        except:
            pass
        
        tx.run(f"""
            CREATE VECTOR INDEX schema_embedding_index IF NOT EXISTS
            FOR (n:SchemaElement) ON (n.embedding)
            OPTIONS {{
                indexConfig: {{
                    `vector.dimensions`: {EMBEDDING_DIM},
                    `vector.similarity_function`: 'cosine'
                }}
            }}
        """)
    
    def store_node_embedding(tx, node_name, embedding):
        """將嵌入向量存入 Neo4j 節點"""
        tx.run("""
            MATCH (n:SchemaElement {name: $name})
            SET n.embedding = $embedding
        """, name=node_name, embedding=embedding)
    
    with driver.session() as session:
        session.execute_write(create_vector_index)
        print(f"✓ 向量索引已建立 (維度: {EMBEDDING_DIM})")
        
        for i, (node_name, embedding) in enumerate(node_embeddings.items(), 1):
            session.execute_write(store_node_embedding, node_name, embedding)
            if i % 10 == 0:
                print(f"✓ 已存入 {i}/{len(node_embeddings)} 個節點...")
        
        print(f"✓ 完成！共存入 {len(node_embeddings)} 個節點的嵌入向量")
    print()
    
    # Step 8: 使用 Neo4j 向量搜尋
    print("=" * 60)
    print("Step 8: 使用 Neo4j 向量搜尋")
    print("=" * 60)
    
    def query_similar_nodes(tx, embedding, top_k=3):
        """使用向量搜尋查詢最相似的節點"""
        result = tx.run("""
            CALL db.index.vector.queryNodes('schema_embedding_index', $k, $vector)
            YIELD node, score
            RETURN node.name AS name, score
            ORDER BY score DESC
        """, vector=embedding, k=top_k)
        return result.data()
    
    # 為每個 Markdown 檔案執行向量搜尋
    all_search_results = {}
    with driver.session() as session:
        for filename, md_embedding in markdown_embeddings.items():
            similar_nodes = session.execute_read(query_similar_nodes, md_embedding, 3)
            all_search_results[filename] = similar_nodes
            
            print(f"\n{filename} 的 Neo4j 向量搜尋結果 (前 3 名):")
            for i, node in enumerate(similar_nodes, 1):
                print(f"  {i}. {node['name']} (相似度: {node['score']:.4f})")
    print()
    
    # Step 9: 查詢最相似節點的子樹
    print("=" * 60)
    print("Step 9: 查詢目標節點的子樹")
    print("=" * 60)
    
    def query_children(tx, node_name):
        """查詢節點的子節點"""
        result = tx.run("""
            MATCH (parent:SchemaElement {name: $name})-[r]->(child:SchemaElement)
            RETURN child.name AS child_name, type(r) AS relationship
            LIMIT 20
        """, name=node_name)
        return result.data()
    
    # 為每個 Markdown 檔案的前 3 個節點查詢子樹
    with driver.session() as session:
        for filename, similar_nodes in all_search_results.items():
            print(f"\n{'='*50}")
            print(f"📄 {filename}")
            print(f"{'='*50}")
            
            if similar_nodes:
                for i, node_info in enumerate(similar_nodes, 1):
                    target_node = node_info['name']
                    score = node_info['score']
                    print(f"\n  [{i}] {target_node} (相似度: {score:.4f})")
                    
                    children = session.execute_read(query_children, target_node)
                    if children:
                        print(f"      ↳ 子節點:")
                        for child in children:
                            print(f"         - {child['child_name']} ({child['relationship']})")
                    else:
                        print(f"      ↳ (無子節點)")
            else:
                print(f"  ⚠️  未找到相似節點")
    
    print()
    driver.close()
    
    print("=" * 60)
    print("完成！")
    print("=" * 60)
    print("\n總結:")
    print(f"1. 從 Neo4j 抓取了 {len(node_names)} 個節點")
    print(f"2. 處理了 {len(node_embeddings)} 個節點的嵌入向量")
    print(f"3. 處理了 {len(markdown_embeddings)} 個 Markdown 檔案")
    print(f"4. 每個檔案搜尋前 3 個最相似節點及其子樹")
  
    
except Exception as e:
    print(f"錯誤: {e}")
    import traceback
    traceback.print_exc()
    print("\n請確認:")
    print("1. Neo4j 是否正在運行？")


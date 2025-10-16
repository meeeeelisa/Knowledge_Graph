#!/usr/bin/env python3
"""
從 preliminaryRqmts.xsd 建立知識圖譜到 Neo4j
只包含 element 節點和它們之間的關係
"""

import xmlschema
from neo4j import GraphDatabase
from typing import List, Tuple, Set

def parse_xsd_elements_only(xsd_path: str) -> List[Tuple[str, str, str]]:
    """
    解析 XSD 並提取 element 之間的關係
    只提取父子關係，不包含 attribute 和 type
    
    Returns:
        List of triples: (parent_element, relationship, child_element)
    """
    schema = xmlschema.XMLSchema(xsd_path)
    triples = []
    processed = set()
    
    def extract_elements(element, parent_name=None):
        """遞迴提取元素及其子元素"""
        if element is None:
            return
        
        # 獲取元素名稱
        element_name = None
        if hasattr(element, 'name') and element.name:
            element_name = element.name.split('}')[-1] if '}' in str(element.name) else str(element.name)
        
        if not element_name:
            return
        
        # 避免重複處理
        key = f"{parent_name}:{element_name}"
        if key in processed:
            return
        processed.add(key)
        
        # 如果有父元素，建立關係
        if parent_name:
            triples.append((parent_name, "HAS_CHILD", element_name))
            print(f"  {parent_name} -> {element_name}")
        
        # 處理子元素
        if hasattr(element, 'type'):
            elem_type = element.type
            
            # 處理 sequence
            if hasattr(elem_type, 'content') and hasattr(elem_type.content, 'iter_elements'):
                for child in elem_type.content.iter_elements():
                    extract_elements(child, element_name)
            
            # 處理 choice
            if hasattr(elem_type, 'content') and hasattr(elem_type.content, 'iter_model'):
                for group in elem_type.content.iter_model():
                    if hasattr(group, 'iter_elements'):
                        for child in group.iter_elements():
                            extract_elements(child, element_name)
    
    print("開始解析 XSD 元素結構...")
    print("=" * 60)
    
    # 從所有全局元素開始
    for elem_name, elem in schema.elements.items():
        # 去除命名空間前綴
        clean_name = elem_name.split('}')[-1] if '}' in elem_name else elem_name
        print(f"\n處理根元素: {clean_name}")
        extract_elements(elem, None)
    
    print("=" * 60)
    print(f"共提取 {len(triples)} 個關係")
    
    return triples


def print_triples(triples: List[Tuple[str, str, str]]) -> None:
    """打印三元組"""
    print("\n" + "=" * 60)
    print("提取的關係三元組:")
    print("=" * 60)
    
    # 按照父元素分組
    from collections import defaultdict
    grouped = defaultdict(list)
    for subject, predicate, obj in triples:
        grouped[subject].append((predicate, obj))
    
    for parent in sorted(grouped.keys()):
        print(f"\n{parent}:")
        for rel, child in grouped[parent]:
            print(f"  └─ {rel} → {child}")
    
    print("=" * 60)


def connect_to_neo4j(neo4j_url: str, neo4j_user: str, neo4j_password: str) -> GraphDatabase.driver:
    """連接到 Neo4j 資料庫"""
    try:
        driver = GraphDatabase.driver(neo4j_url, auth=(neo4j_user, neo4j_password))
        # 測試連接
        with driver.session() as session:
            result = session.run("RETURN 1")
            result.single()
        print(f"✓ 成功連接到 Neo4j: {neo4j_url}")
        return driver
    except Exception as e:
        print(f"✗ 連接 Neo4j 失敗: {e}")
        raise


def clear_database(driver: GraphDatabase.driver) -> None:
    """清空資料庫"""
    def clear_all(tx):
        tx.run("MATCH (n:SchemaElement) DETACH DELETE n")
    
    with driver.session() as session:
        session.execute_write(clear_all)
        print("✓ 已清空舊的 SchemaElement 節點")


def insert_triples_to_neo4j(driver: GraphDatabase.driver, triples: List[Tuple[str, str, str]]) -> None:
    """
    將三元組插入 Neo4j 知識圖譜
    
    Args:
        driver: Neo4j driver instance
        triples: List of triples to insert
    """
    
    # 建立節點和關係
    def create_relationship(tx, subject: str, predicate: str, obj: str):
        tx.run("""
            MERGE (s:SchemaElement {name: $subject})
            MERGE (o:SchemaElement {name: $object})
            MERGE (s)-[r:HAS_CHILD]->(o)
        """, subject=subject, object=obj)
    
    with driver.session() as session:
        total = len(triples)
        print(f"\n開始插入 {total} 個關係到 Neo4j...")
        
        for i, (subject, predicate, obj) in enumerate(triples, 1):
            session.execute_write(create_relationship, subject, predicate, obj)
            if i % 10 == 0:
                print(f"  進度: {i}/{total}")
    
    print(f"✓ 成功插入 {total} 個關係到 Neo4j!")


def print_statistics(driver: GraphDatabase.driver) -> None:
    """打印統計資訊"""
    def get_stats(tx):
        # 節點數量
        node_count = tx.run("MATCH (n:SchemaElement) RETURN count(n) as count").single()["count"]
        
        # 關係數量
        rel_count = tx.run("MATCH ()-[r:HAS_CHILD]->() RETURN count(r) as count").single()["count"]
        
        # 根節點（沒有入度的節點）
        root_nodes = tx.run("""
            MATCH (n:SchemaElement)
            WHERE NOT (n)<-[:HAS_CHILD]-()
            RETURN n.name as name
            ORDER BY name
        """).values()
        
        # 葉節點（沒有出度的節點）
        leaf_nodes = tx.run("""
            MATCH (n:SchemaElement)
            WHERE NOT (n)-[:HAS_CHILD]->()
            RETURN n.name as name
            ORDER BY name
        """).values()
        
        return node_count, rel_count, root_nodes, leaf_nodes
    
    with driver.session() as session:
        node_count, rel_count, root_nodes, leaf_nodes = session.execute_read(get_stats)
    
    print("\n" + "=" * 60)
    print("知識圖譜統計資訊:")
    print("=" * 60)
    print(f"節點總數: {node_count}")
    print(f"關係總數: {rel_count}")
    print(f"\n根節點 ({len(root_nodes)}):")
    for name in root_nodes:
        print(f"  - {name[0]}")
    print(f"\n葉節點 ({len(leaf_nodes)}):")
    for name in leaf_nodes[:10]:  # 只顯示前 10 個
        print(f"  - {name[0]}")
    if len(leaf_nodes) > 10:
        print(f"  ... 還有 {len(leaf_nodes) - 10} 個葉節點")
    print("=" * 60)


if __name__ == "__main__":
    # 解析 XSD 並提取元素關係
    print("步驟 1: 解析 preliminaryRqmts.xsd")
    print("=" * 60)
    triples = parse_xsd_elements_only("preliminaryRqmts.xsd")
    
    # 打印三元組
    print_triples(triples)
    
    # 連接 Neo4j
    print("\n步驟 2: 連接到 Neo4j")
    print("=" * 60)
    neo4j_url = "bolt://localhost:7687"
    neo4j_user = "neo4j"
    neo4j_password = "12345678"
    
    driver = connect_to_neo4j(neo4j_url, neo4j_user, neo4j_password)
    
    try:
        # 清空舊數據
        print("\n步驟 3: 清空舊數據")
        print("=" * 60)
        clear_database(driver)
        
        # 插入三元組
        print("\n步驟 4: 插入三元組到 Neo4j")
        print("=" * 60)
        insert_triples_to_neo4j(driver, triples)
        
        # 打印統計資訊
        print("\n步驟 5: 統計資訊")
        print_statistics(driver)
        
    finally:
        driver.close()
    
    print("\n" + "=" * 60)
    print("✅ 知識圖譜建立完成!")
    print("=" * 60)
    print("\n下一步:")
    print("1. 在 Neo4j Browser 中查看圖譜:")
    print("   MATCH (n:SchemaElement {name: 'preliminaryRqmts'})-[r:HAS_CHILD]->(m)")
    print("   RETURN n, r, m")
    print("\n2. 執行向量搜尋測試:")
    print("   python3 embedding_from_neo4j.py")

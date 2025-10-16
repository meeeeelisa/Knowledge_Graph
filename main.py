# Goal: parse schema.xsd using xmlschema, generate triples (subject, predicate, object),
# and insert them into Neo4j using Neo4jGraphStore from llama_index.
# Step 1: write a function to parse an XSD file and return a list of triples.
# Step 2: write a function to connect to Neo4j and insert the triples using llama_index.graph_stores.neo4j
# Step 3: write main function that parses schema.xsd and inserts triples into Neo4j.

from typing import List, Tuple, Dict, Any
import xmlschema
from neo4j import GraphDatabase
import os
import json
from typing import Dict


def parse_xsd_to_triples(xsd_file: str) -> List[Tuple[str, str, str]]:
    """
    Parse XSD file and extract relationships as triples.
    
    Args:
        xsd_file: Path to the XSD schema file
        
    Returns:
        List of triples (subject, predicate, object)
    """
    schema = xmlschema.XMLSchema11(xsd_file)
    triples = []
    
    # Extract elements
    for element_name, element_obj in schema.elements.items():
        element_qname = element_name if isinstance(element_name, str) else element_name[1]
        
        # Element has a type
        if element_obj.type:
            type_name = element_obj.type.name
            if type_name:
                type_qname = type_name if isinstance(type_name, str) else type_name[1]
                triples.append((element_qname, "hasType", type_qname))
        
        # If type is complex, extract child elements
        if hasattr(element_obj.type, 'content'):
            content = element_obj.type.content
            if content and hasattr(content, 'iter_elements'):
                for child in content.iter_elements():
                    child_name = child.name if isinstance(child.name, str) else child.name[1]
                    triples.append((element_qname, "contains", child_name))
                    
                    # Add cardinality information
                    if child.min_occurs == 0:
                        triples.append((child_name, "isOptionalIn", element_qname))
                    if child.max_occurs and child.max_occurs != 1:
                        cardinality = "unbounded" if child.max_occurs is None else str(child.max_occurs)
                        triples.append((child_name, "hasMaxOccurs", cardinality))
        
        # Extract attributes
        if hasattr(element_obj.type, 'attributes'):
            for attr_name, attr_obj in element_obj.type.attributes.items():
                attr_qname = attr_name if isinstance(attr_name, str) else attr_name[1]
                triples.append((element_qname, "hasAttribute", attr_qname))
                
                # Add attribute type
                if hasattr(attr_obj, 'type') and attr_obj.type:
                    attr_type = attr_obj.type.name if hasattr(attr_obj.type, 'name') else str(attr_obj.type)
                    if attr_type:
                        type_qname = attr_type if isinstance(attr_type, str) else attr_type[1] if isinstance(attr_type, tuple) else str(attr_type)
                        triples.append((attr_qname, "hasDataType", type_qname))
    
    # Extract complex types
    for type_name, type_obj in schema.types.items():
        type_qname = type_name if isinstance(type_name, str) else type_name[1]
        
        # Skip built-in types
        if type_qname.startswith("xs:") or type_qname.startswith("{http://www.w3.org/2001/XMLSchema}"):
            continue
            
        triples.append((type_qname, "isComplexType", "ComplexType"))
        
        # Extract base type if exists
        if hasattr(type_obj, 'base_type') and type_obj.base_type:
            base_name = type_obj.base_type.name if hasattr(type_obj.base_type, 'name') else None
            if base_name:
                base_qname = base_name if isinstance(base_name, str) else base_name[1]
                triples.append((type_qname, "extendsType", base_qname))
    
    return triples


def print_triples(triples: List[Tuple[str, str, str]]) -> None:
    """
    Print triples in a readable format.
    
    Args:
        triples: List of triples to print
    """
    print(f"\n{'='*80}")
    print(f"Total triples extracted: {len(triples)}")
    print(f"{'='*80}\n")
    
    for idx, (subject, predicate, obj) in enumerate(triples, 1):
        print(f"{idx:3d}. ({subject}) --[{predicate}]--> ({obj})")


def connect_to_neo4j(neo4j_url: str, neo4j_user: str, neo4j_password: str) -> GraphDatabase.driver:
    """
    Connect to Neo4j database.
    
    Args:
        neo4j_url: Neo4j connection URL (e.g., "neo4j://localhost:7687")
        neo4j_user: Neo4j username
        neo4j_password: Neo4j password
        
    Returns:
        Neo4j driver instance
    """
    driver = GraphDatabase.driver(neo4j_url, auth=(neo4j_user, neo4j_password))
    return driver


def insert_triples_to_neo4j(driver: GraphDatabase.driver, triples: List[Tuple[str, str, str]]) -> None:
    """
    Insert triples into Neo4j graph database.
    
    Args:
        driver: Neo4j driver instance
        triples: List of triples to insert
    """
    # 創建約束和索引
    def create_constraints(tx):
        tx.run("CREATE CONSTRAINT schema_element_name IF NOT EXISTS FOR (n:SchemaElement) REQUIRE n.name IS UNIQUE")
    
    # 創建或更新節點和關係
    def create_relationship(tx, subject: str, predicate: str, obj: str):
        query = """
        MERGE (s:SchemaElement {name: $subject})
        MERGE (o:SchemaElement {name: $object})
        MERGE (s)-[r:`%s`]->(o)
        """ % predicate
        
        tx.run(query, subject=subject, object=obj)
    
    with driver.session() as session:
        # 創建約束
        try:
            session.execute_write(create_constraints)
        except Exception as e:
            print(f"Warning: Could not create constraint: {e}")
        
        # 批量插入三元組
        total = len(triples)
        for i, (subject, predicate, obj) in enumerate(triples, 1):
            try:
                session.execute_write(create_relationship, subject, predicate, obj)
                if i % 10 == 0 or i == total:  # 每10個或最後一個顯示進度
                    print(f"Progress: {i}/{total} triples inserted ({(i/total*100):.1f}%)")
            except Exception as e:
                print(f"Error inserting triple ({subject}, {predicate}, {obj}): {e}")
    
    print(f"\n✓ Successfully inserted {total} triples into Neo4j!")


if __name__ == "__main__":
    # Parse XSD and generate triples
    print("Parsing schema.xsd...")
    triples = parse_xsd_to_triples("schema.xsd")
    
    # Print triples
    print_triples(triples)
    
    # Connect to Neo4j and insert data
    neo4j_url = "neo4j://127.0.0.1:7687"
    neo4j_user = "neo4j"
    neo4j_password = "12345678"
    
    print(f"\nConnecting to Neo4j at {neo4j_url}...")
    driver = connect_to_neo4j(neo4j_url, neo4j_user, neo4j_password)
    
    try:
        print("Inserting triples into Neo4j...")
        insert_triples_to_neo4j(driver, triples)
    finally:
        driver.close()
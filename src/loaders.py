import json
import sqlite3
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader
from src.config import POLICY_DOC, HANDDBOOK_PDF, PRODUCTS_JSON, COMPANY_DB


def load_policy_docx() -> List[Document]:
    loader = Docx2txtLoader(str(POLICY_DOC))
    docs = loader.load()

    for d in docs:
        d.metadata.update(
            {
                "source": POLICY_DOC.name,
                "source_type": "docx",
                "record_type": "policy",
                "department": "HR",
            }
        )

    return docs


def load_handbook_pdf() -> List[Document]:
    loader = PyPDFLoader(str(HANDDBOOK_PDF))
    docs = loader.load()

    for d in docs:
        d.metadata.update(
            {
                "source": HANDDBOOK_PDF.name,
                "source_type": "pdf",
                "record_type": "handbook",
                "department": "HR",
            }
        )

    return docs

#   --------------------------------------------------------------
#   3)  JSON    products    —   CUSTOM  PROCESSOR
#   --------------------------------------------------------------

def load_products() -> List[Document]:
    data = json.loads(PRODUCTS_JSON.read_text())
    products = data if isinstance(data, list) else data.get("products", [])

    documents = []
    for p in products:
        name = p.get("name", "Unknown")
        category = p.get("category", "")
        pricing = p.get("pricing", {})
        price_str = ", ".join([f"{tier}: ${price}" for tier, price in pricing.items()])
        features = p.get("features", [])
        specs = p.get("specs", {})
        specs_str = ", ".join([f"{k}: {v}" for k, v in specs.items()])

        content = (
            f"Product: {name}\n"
            f"Category: {category}\n"
            f"Pricing: {price_str}\n"
            f"Key features: {', '.join(features)}.\n"
            f"Specs: {specs_str}"
        )

        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": PRODUCTS_JSON.name,
                    "source_type": "json",
                    "record_type": "product",
                    "product_id": p.get("id", ""),
                    "category": category,
                    "is_flagship": p.get("is_flagship", False),
                },
            )
        )

    return documents

#   --------------------------------------------------------------
#   4)  SQL —   CUSTOM  PROCESSOR
#   --------------------------------------------------------------

def load_sql() -> List[Document]:
    conn = sqlite3.connect(str(COMPANY_DB))
    cur = conn.cursor()
    docs = []

    for row in cur.execute(
        "SELECT emp_id, first_name || ' ' || last_name, job_title, department, hire_date FROM employees"
    ).fetchall():
        emp_id, name, role, dept, hire_date = row
        docs.append(
            Document(
                page_content=(
                    f"Employee: {name}\n"
                    f"Role: {role}\n"
                    f"Department: {dept}\n"
                    f"Hire Date: {hire_date}"
                ),
                metadata={
                    "source": COMPANY_DB.name,
                    "source_type": "sql",
                    "record_type": "employee",
                    "employee_id": emp_id,
                    "department": dept,
                },
            )
        )

    for row in cur.execute(
        """
        SELECT p.proj_id, p.project_name, p.status, p.budget, e.first_name || ' ' || e.last_name, e.job_title
        FROM projects p
        LEFT JOIN employees e ON p.lead_emp_id = e.emp_id
        """
    ).fetchall():
        pid, pname, status, budget, lead, lead_role = row
        docs.append(
            Document(
                page_content=(
                    f"Project: {pname}\n"
                    f"Status: {status}\n"
                    f"Budget: ${budget:,.2f}\n"
                    f"Project Lead: {lead} ({lead_role})"
                ),
                metadata={
                    "source": COMPANY_DB.name,
                    "source_type": "sql",
                    "record_type": "project",
                    "project_id": pid,
                    "status": status,
                },
            )
        )

    conn.close()
    return docs


def load_all() -> list[Document]:
    return load_policy_docx() + load_handbook_pdf() + load_products() + load_sql()

import os
import json
import uuid
from dotenv import load_dotenv  # <-- Add this line

# Load the environment variables from your .env file right at startup
load_dotenv()  # <-- Add this line

from contextlib import asynccontextmanager
from datetime import datetime, date
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy import String, Integer, Numeric, DateTime, Date, select
from google import genai
from google.genai import types


# =====================================================================
# 1. LIFESPAN MANAGEMENT (METHOD 2: AUTO-CREATE TABLES ON STARTUP)
# =====================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Automated Lifespan Handler: Executes immediately on server launch.
    Automatically connects to Neon and sets up all missing tables.
    """
    print("⏳ [DATABASE INFO]: Synchronizing structural tables with Neon cloud...")
    try:
        async with engine.begin() as conn:
            # Safely runs CREATE TABLE IF NOT EXISTS on Neon
            await conn.run_sync(Base.metadata.create_all)
        print("🚀 [DATABASE INFO]: Relational tables successfully verified or created.")
    except Exception as e:
        print(f"❌ [DATABASE ERROR]: Failed to initialize database tables: {e}")
        raise e
    yield
    # Cleanup connection pool when shutting down
    await engine.dispose()
    print("🛑 [DATABASE INFO]: Connection pool closed gracefully.")


# =====================================================================
# 2. APPLICATION SETUP & CONFIGURATIONS
# =====================================================================
app = FastAPI(
    title="CBZ Enterprise Factoring Engine",
    description="Asynchronous FinTech API Layer mapping statistical underwriting and Gemini AI validation logic",
    version="2.0.0",
    lifespan=lifespan
)

# CORS Protection Configuration
ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:5173",
    "https://cbz-factoring.vercel.app"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATABASE_URL = os.getenv("DATABASE_URL")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not DATABASE_URL or not GEMINI_API_KEY:
    raise RuntimeError("CRITICAL ERROR: High-security cloud credentials are completely unmapped in .env.")

# Automatically modify connection string for asynchronous operations
if DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+asyncpg://", 1)

# Safely remove trailing synchronous SSL arguments if present to prevent asyncpg parameter conflicts
if "?sslmode=" in DATABASE_URL:
    DATABASE_URL = DATABASE_URL.split("?")[0]

# Asynchronous Pool Initialization with native SSL pass-through configuration flags
engine = create_async_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    echo=False,
    connect_args={"ssl": "require"}
)
AsyncSessionLocal = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)

# Initialize the Native Google GenAI Client
ai_client = genai.Client(api_key=GEMINI_API_KEY)


# DB Dependency injection wrapper
async def get_db():
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


# =====================================================================
# 3. ORM SCHEMA DEFINITIONS (The Tables Python Will Generate)
# =====================================================================
class Base(DeclarativeBase):
    pass


class UserORM(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(50), default="sme")  # 'sme', 'admin', 'buyer'
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class CompanyORM(Base):
    __tablename__ = "companies"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    company_name: Mapped[str] = mapped_column(String(255), nullable=False)
    registration_number: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    industry_sector: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    ml_credit_score: Mapped[int] = mapped_column(Integer, default=50)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class InvoiceORM(Base):
    __tablename__ = "invoices"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    invoice_number: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, index=True)
    company_id: Mapped[int] = mapped_column(Integer, nullable=False)
    debtor_name: Mapped[str] = mapped_column(String(255), nullable=False)
    amount: Mapped[float] = mapped_column(Numeric(15, 2), nullable=False)
    issue_date: Mapped[date] = mapped_column(Date, nullable=False)
    due_date: Mapped[date] = mapped_column(Date, nullable=False)
    discount_rate: Mapped[float] = mapped_column(Numeric(5, 2), default=0.00)
    advance_amount: Mapped[float] = mapped_column(Numeric(15, 2), default=0.00)
    status: Mapped[str] = mapped_column(String(50), default="Pending")
    gemini_fraud_audit: Mapped[str] = mapped_column(String(50), default="Unassessed")
    confidence_index: Mapped[float] = mapped_column(Numeric(5, 2), default=0.00)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class EcoCashTransactionORM(Base):
    __tablename__ = "ecocash_transactions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    invoice_id: Mapped[int] = mapped_column(Integer, nullable=False)
    correlator_id: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, index=True)
    phone_number: Mapped[str] = mapped_column(String(20), nullable=False)
    amount: Mapped[float] = mapped_column(Numeric(15, 2), nullable=False)
    transaction_status: Mapped[str] = mapped_column(String(50), default="Initiated")
    disbursed_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


# =====================================================================
# 4. DATA VALIDATION SCHEMAS & CONTROLLERS
# =====================================================================
class InvoiceExtractionStructure(BaseModel):
    invoice_number: str = Field(description="The unique code tracking string of the document header")
    debtor_name: str = Field(
        description="The formal institution or buyer responsible for settling the invoice payment balance")
    amount: float = Field(description="The total monetary value or balance listed on the document layout")
    issue_date: str = Field(description="The date of document transaction generation in standard YYYY-MM-DD formatting")
    due_date: str = Field(description="The targeted maturity deadline in standard YYYY-MM-DD format")


class ChatPayload(BaseModel):
    message: str
    history: Optional[List[Dict[str, str]]] = []


@app.get("/api/health")
async def engine_health_ping():
    return {"status": "online", "system": "CBZ Async Core Engine", "timestamp": datetime.utcnow()}


@app.post("/api/invoices/extract")
async def extract_invoice_via_gemini_vision(file_b64: str):
    """Processes uploaded Base64 PDF files asynchronously using Gemini Vision."""
    try:
        extraction_prompt = "Perform deep optical text parsing on this asset structure. Extract all relevant metadata matching the schema rules exactly."
        response = await ai_client.aio.models.generate_content(
            model='gemini-2.5-flash',
            contents=[
                types.Part.from_bytes(data=bytes(file_b64, 'utf-8'), mime_type='application/pdf'),
                extraction_prompt
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=InvoiceExtractionStructure,
                temperature=0.1
            )
        )
        return {"status": "success", "extracted_data": json.loads(response.text)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Vision runtime exception: {str(e)}")


@app.post("/api/factoring/calculate/{invoice_id}")
async def execute_underwriting_and_pricing_engine(invoice_id: int, db: AsyncSession = Depends(get_db)):
    """Executes dynamic underwriting formulas mixed with Gemini fraud detection."""
    query_result = await db.execute(select(InvoiceORM).where(InvoiceORM.id == invoice_id))
    invoice = query_result.scalar_one_or_none()

    if not invoice:
        raise HTTPException(status_code=404, detail="The targeted invoice asset was not discovered in the system.")

    try:
        audit_context = f"""
        Execute deep strategic operational financial auditing on this transaction matrix:
        - Tracking Invoice ID: {invoice.invoice_number}
        - Operational Funding Exposure: ${invoice.amount}
        - Debtor Target Corporation: {invoice.debtor_name}

        Check if the data points out high-risk indicators of double-financing.
        Provide a concise summary ending explicitly with [VERIFIED_SAFE] or [HIGH_FRAUD_RISK].
        """
        response = await ai_client.aio.models.generate_content(
            model='gemini-2.5-flash',
            contents=audit_context,
            config=types.GenerateContentConfig(temperature=0.2)
        )

        analysis_report = response.text
        base_discount_premium = 6.50

        if "risk" in analysis_report.lower() or "fraud" in analysis_report.lower():
            invoice.gemini_fraud_audit = "Flagged"
            invoice.discount_rate = base_discount_premium + 5.00
            invoice.status = "Flagged"
        else:
            invoice.gemini_fraud_audit = "Verified"
            invoice.discount_rate = base_discount_premium
            invoice.status = "Approved"

        invoice.advance_amount = float(invoice.amount) * (1.0 - (float(invoice.discount_rate) / 100.0))
        invoice.confidence_index = 96.40

        await db.commit()
        return {
            "status": "completed",
            "invoice_number": invoice.invoice_number,
            "fraud_rating": invoice.gemini_fraud_audit,
            "calculated_discount_rate": f"{invoice.discount_rate}%",
            "cash_advance_disbursement": invoice.advance_amount,
            "justification_log": analysis_report
        }
    except Exception as e:
        await db.rollback()
        raise HTTPException(status_code=500, detail=f"Dynamic pricing runtime failure: {str(e)}")


@app.post("/api/payments/disburse/ecocash/{invoice_id}")
async def trigger_mock_ecocash_payout(invoice_id: int, phone_number: str, db: AsyncSession = Depends(get_db)):
    """Triggers mock immediate local cash disbursement via EcoCash pipeline."""
    query_result = await db.execute(select(InvoiceORM).where(InvoiceORM.id == invoice_id))
    invoice = query_result.scalar_one_or_none()

    if not invoice:
        raise HTTPException(status_code=404, detail="Invoice record mismatch.")
    if invoice.status != "Approved":
        raise HTTPException(status_code=400, detail="Cannot distribute funds for a locked or flagged profile.")

    generated_reference = f"EC-{uuid.uuid4().hex[:8].upper()}"
    invoice.status = "Disbursed"

    await db.commit()
    return {
        "status": "Success",
        "ecocash_correlator_id": generated_reference,
        "amount_disbursed": invoice.advance_amount,
        "recipient_msisdn": phone_number,
        "message": f"Successfully disbursed ${invoice.advance_amount} via mock EcoCash API handshake."
    }


@app.post("/api/ai/chat")
async def contextual_assistant_chat(payload: ChatPayload):
    """Interactive chatbot panel leveraging Gemini for operational underwriting assistance."""
    try:
        chat_turns = []
        for historical_turn in payload.history:
            role = "user" if historical_turn.get("role") == "user" else "model"
            chat_turns.append(
                types.Content(role=role, parts=[types.Part.from_text(text=historical_turn.get("message"))]))

        chat_turns.append(types.Content(role="user", parts=[types.Part.from_text(text=payload.message)]))

        system_instruction = """
        You are the CBZ Invoice Factoring Platform Elite Assistant. 
        You operate within a digital financial ecosystem serving Zimbabwean SMEs backed by the Afreximbank US$10 Million facility template.
        You understand dynamic linear discount math, automatic risk premium models, and EcoCash settlement pipelines.
        Always provide professional, clean, and elite institutional banking advice.
        """
        response = await ai_client.aio.models.generate_content(
            model='gemini-2.5-flash',
            contents=chat_turns,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.3
            )
        )
        return {"response": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Conversational runtime exception: {str(e)}")
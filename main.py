#!/usr/bin/env python3
"""
main.py

FastAPI server that catalogs a garment image using Google's Gemini API
and returns a structured JSON record.

Setup:
    pip install google-genai fastapi uvicorn python-multipart

    export GEMINI_API_KEY="your-api-key"

Usage:
    uvicorn main:app --reload

    curl -X POST http://localhost:8000/catalog \
         -F "image=@shirt.jpg"
"""

import json
import mimetypes
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

MODEL = "gemini-2.5-flash"

SYSTEM_PROMPT = """
You are a wardrobe cataloguer.

You are shown a photo of a SINGLE garment (it may be on a hanger,
laid flat, or held up).

Return ONLY a JSON object matching the provided schema.

Rules:
- Always pick the closest allowed value.
- Never invent new enum values.
- If unsure, make your best single guess.
- No markdown.
- No explanations.
- No code fences.
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "category": {
            "type": "string",
            "enum": [
                "t_shirt",
                "top",
                "shirt",
                "polo",
                "kurta",
                "sweater",
                "hoodie",
                "jacket",
                "jeans",
                "chinos",
                "trousers",
                "sweatpants",
                "shorts",
                "dress",
                "skirt",
                "other",
            ],
        },
        "color": {"type": "string"},
        "pattern": {
            "type": "string",
            "enum": [
                "solid",
                "graphic_print",
                "striped",
                "checked",
                "floral",
                "colorblock",
                "other",
            ],
        },
        "sleeve": {
            "type": "string",
            "enum": [
                "none",
                "short",
                "three_quarter",
                "long",
            ],
        },
        "formality": {
            "type": "integer",
            "minimum": 1,
            "maximum": 5,
        },
        "season": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": [
                    "summer",
                    "monsoon",
                    "winter",
                    "all_season",
                ],
            },
        },
        "summary": {
            "type": "string",
        },
    },
    "required": [
        "category",
        "color",
        "pattern",
        "sleeve",
        "formality",
        "season",
        "summary",
    ],
    "additionalProperties": False,
}


class GarmentCatalog(BaseModel):
    category: str
    color: str
    pattern: str
    sleeve: str
    formality: int
    season: list[str]
    summary: str


app = FastAPI(
    title="Vision Server",
    description="Catalog garment images using Gemini.",
    version="1.0.0",
)


def get_mime_type(filename: str) -> str:
    mime_type, _ = mimetypes.guess_type(filename)
    return mime_type or "image/jpeg"


def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY environment variable is not set.",
        )
    return genai.Client(api_key=api_key)


@app.post("/catalog", response_model=GarmentCatalog)
async def catalog_garment(image: UploadFile = File(...)) -> JSONResponse:
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(
            status_code=422,
            detail="Uploaded file must be an image.",
        )

    image_bytes = await image.read()
    mime_type = get_mime_type(image.filename or "") or image.content_type

    client = get_gemini_client()

    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(
                data=image_bytes,
                mime_type=mime_type,
            ),
            "Catalog this garment and return JSON only.",
        ],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0,
            response_mime_type="application/json",
            response_json_schema=SCHEMA,
        ),
    )

    if not response.text:
        raise HTTPException(
            status_code=502,
            detail="Gemini returned an empty response.",
        )

    return JSONResponse(content=json.loads(response.text))


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}

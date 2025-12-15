import io
import base64
import matplotlib.pyplot as plt
import pandas as pd
from azure.storage.blob import BlobServiceClient
import os
from dotenv import load_dotenv

# Load .env at module import
load_dotenv()

def encode_chart_to_base64(fig):
    """
    Encode a matplotlib figure to base64 PNG string.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode("utf-8")
    return f"data:image/png;base64,{img_base64}"

def dataframe_to_html(df):
    """
    Convert a pandas DataFrame to HTML.
    """
    return df.to_html()

def dataframe_to_markdown(df):
    """
    Convert a pandas DataFrame to Markdown.
    """
    return df.to_markdown()

def dataframe_to_json(df):
    """
    Convert a pandas DataFrame to JSON.
    """
    return df.to_json(orient="records")

def get_blob_service_client(connection_string=None):
    """
    Get Azure BlobServiceClient from connection string.
    If not provided, loads from .env.
    """
    if connection_string is None:
        connection_string = os.getenv("AZURE_BLOB_CONNECTION_STRING")
    return BlobServiceClient.from_connection_string(connection_string)

def get_openai_api_key():
    """
    Get OpenAI API key from .env.
    """
    return os.getenv("OPENAI_API_KEY")

def get_azure_blob_config():
    """
    Get Azure Blob Storage config from .env.
    Returns (connection_string, container_name)
    """
    return (
        os.getenv("AZURE_BLOB_CONNECTION_STRING"),
        os.getenv("AZURE_BLOB_CONTAINER_NAME")
    )

def get_redis_config():
    """
    Get Redis config from .env.
    Returns (host, port, db)
    """
    return (
        os.getenv("REDIS_HOST", "localhost"),
        int(os.getenv("REDIS_PORT", 6379)),
        int(os.getenv("REDIS_DB", 0))
    )

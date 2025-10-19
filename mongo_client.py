import os
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, PyMongoError

# === Config ===
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = "DB-legal"
COLLECTION_NAME = "conversations"

# === Connect to MongoDB ===
try:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    print(f"✅ Connected to MongoDB at {MONGO_URI}")
    client.admin.command("ping")  # Force connection check
    db = client[DB_NAME]
    collection = db[COLLECTION_NAME]
except ConnectionFailure as e:
    print(f"❌ Could not connect to MongoDB: {e}")
    client = None
    db = None
    collection = None


# === Save a conversation (insert or update by ID) ===
def save_conversation_to_mongo(session_data: dict):
    if collection is None:
        print("⚠️ MongoDB collection not available. Skipping save.")
        return

    conversation_id = session_data.get("id")
    if not conversation_id:
        print("❌ Error: session_data is missing 'id'.")
        return

    try:
        collection.update_one(
            {"_id": conversation_id},
            {"$set": session_data},
            upsert=True
        )
        print(f"✅ Conversation '{conversation_id}' saved to MongoDB.")
    except PyMongoError as e:
        print(f"❌ Error saving conversation '{conversation_id}': {e}")


# === Retrieve a conversation by ID ===
def get_conversation_from_mongo(conversation_id: str) -> dict | None:
    if collection is None:
        print("⚠️ MongoDB collection not available. Skipping fetch.")
        return None

    try:
        data = collection.find_one({"_id": conversation_id})
        if data:
            print(f"📄 Conversation '{conversation_id}' retrieved.")
        else:
            print(f"⚠️ Conversation '{conversation_id}' not found.")
        return data
    except PyMongoError as e:
        print(f"❌ Error fetching conversation '{conversation_id}': {e}")
        return None

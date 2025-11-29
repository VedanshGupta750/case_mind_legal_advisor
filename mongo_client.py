import os
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, PyMongoError

# === Config ===
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = "DB-legal"
CONVERSATIONS_COLLECTION = "conversations"
USERS_COLLECTION = "users"
CASES_COLLECTION = "cases"  # <--- ADDED

# === Connect to MongoDB ===
try:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    print(f"✅ Connected to MongoDB at {MONGO_URI}")
    client.admin.command("ping")
    db = client[DB_NAME]
    conversations_collection = db[CONVERSATIONS_COLLECTION]
    users_collection = db[USERS_COLLECTION]
    cases_collection = db[CASES_COLLECTION] # <--- ADDED
    
    # Create indexes
    users_collection.create_index("email", unique=True)
    conversations_collection.create_index("user_id")
    conversations_collection.create_index("case_id") 
    conversations_collection.create_index("created_at")
    cases_collection.create_index("user_id") # <--- ADDED
    
except ConnectionFailure as e:
    print(f"❌ Could not connect to MongoDB: {e}")
    client = None
    db = None
    conversations_collection = None
    users_collection = None
    cases_collection = None

# ... (Keep existing save_conversation_to_mongo functions) ...

def save_conversation_to_mongo(session_data: dict):
    """Save or update conversation in MongoDB"""
    if conversations_collection is None:
        return

    conversation_id = session_data.get("_id")
    if not conversation_id:
        return

    try:
        conversations_collection.update_one(
            {"_id": conversation_id},
            {"$set": session_data},
            upsert=True
        )
    except PyMongoError as e:
        print(f"❌ Error saving conversation '{conversation_id}': {e}")

def get_conversation_from_mongo(conversation_id: str) -> dict | None:
    if conversations_collection is None:
        return None
    try:
        return conversations_collection.find_one({"_id": conversation_id})
    except PyMongoError as e:
        return None

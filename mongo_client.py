import os
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, PyMongoError

# === Config ===
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = "DB-legal"
CONVERSATIONS_COLLECTION = "conversations"
USERS_COLLECTION = "users"

# === Connect to MongoDB ===
try:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    print(f"✅ Connected to MongoDB at {MONGO_URI}")
    client.admin.command("ping")
    db = client[DB_NAME]
    conversations_collection = db[CONVERSATIONS_COLLECTION]
    users_collection = db[USERS_COLLECTION]
    
    # Create indexes
    users_collection.create_index("email", unique=True)
    conversations_collection.create_index("user_id")
    conversations_collection.create_index("created_at")
    
except ConnectionFailure as e:
    print(f"❌ Could not connect to MongoDB: {e}")
    client = None
    db = None
    conversations_collection = None
    users_collection = None


# === Save a conversation (insert or update by ID) ===
def save_conversation_to_mongo(session_data: dict):
    """Save or update conversation in MongoDB"""
    if conversations_collection is None:
        print("⚠️ MongoDB collection not available. Skipping save.")
        return

    conversation_id = session_data.get("_id")
    if not conversation_id:
        print("❌ Error: session_data is missing '_id'.")
        return

    try:
        conversations_collection.update_one(
            {"_id": conversation_id},
            {"$set": session_data},
            upsert=True
        )
        print(f"✅ Conversation '{conversation_id}' saved to MongoDB.")
    except PyMongoError as e:
        print(f"❌ Error saving conversation '{conversation_id}': {e}")


# === Retrieve a conversation by ID ===
def get_conversation_from_mongo(conversation_id: str) -> dict | None:
    """Retrieve conversation from MongoDB by ID"""
    if conversations_collection is None:
        print("⚠️ MongoDB collection not available. Skipping fetch.")
        return None

    try:
        data = conversations_collection.find_one({"_id": conversation_id})
        if data:
            print(f"📄 Conversation '{conversation_id}' retrieved.")
        else:
            print(f"⚠️ Conversation '{conversation_id}' not found.")
        return data
    except PyMongoError as e:
        print(f"❌ Error fetching conversation '{conversation_id}': {e}")
        return None
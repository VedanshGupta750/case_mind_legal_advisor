from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, PyMongoError

# === CONFIG ===
MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "test_db"
COLLECTION_NAME = "test_collection"
TEST_DOC_ID = "test123"

# === CONNECT ===
try:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    client.admin.command('ping')  # Force connection
    print("✅ Connected to MongoDB")
except ConnectionFailure as e:
    print(f"❌ Could not connect to MongoDB: {e}")
    exit(1)

# === DB + COLLECTION ===
db = client[DB_NAME]
collection = db[COLLECTION_NAME]

# === TEST DATA ===
test_data = {
    "_id": TEST_DOC_ID,
    "name": "Test User",
    "messages": ["Hello", "How can I help you?"]
}

# === UPSERT (insert or update) ===
try:
    result = collection.update_one(
        {"_id": TEST_DOC_ID},
        {"$set": test_data},
        upsert=True
    )
    print("✅ Document inserted or updated.")
except PyMongoError as e:
    print(f"❌ Error writing to MongoDB: {e}")
    exit(1)

# === READ BACK ===
try:
    doc = collection.find_one({"_id": TEST_DOC_ID})
    print("📄 Fetched document:")
    print(doc)
except PyMongoError as e:
    print(f"❌ Error reading from MongoDB: {e}")

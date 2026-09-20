import json
import hashlib

# ---------- Load users ----------
try:
    with open("users.json", "r") as file:
        users = json.load(file)
except FileNotFoundError:
    users = []

# ---------- Password Hashing ----------
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

# ---------- Register ----------
def register():
    username = input("Enter username: ")
    password = input("Enter password: ")

    # Check if username already exists
    for user in users:
        if user["username"] == username:
            print("Username already exists!")
            return

    hashed_password = hash_password(password)

    users.append({
        "username": username,
        "password": hashed_password
    })

    with open("users.json", "w") as file:
        json.dump(users, file, indent=4)

    print("Registration Successful!")

# ---------- Login ----------
def login():
    username = input("Enter username: ")
    password = input("Enter password: ")

    hashed_password = hash_password(password)

    for user in users:
        if user["username"] == username and user["password"] == hashed_password:
            print("Login Successful!")
            return

    print("Invalid username or password!")

# ---------- Main Menu ----------
while True:
    print("\n===== AI Chatbot Authentication =====")
    print("1. Register")
    print("2. Login")
    print("3. Exit")

    choice = input("Choose an option: ")

    if choice == "1":
        register()

    elif choice == "2":
        login()

    elif choice == "3":
        print("Goodbye!")
        break

    else:
        print("Invalid choice.")
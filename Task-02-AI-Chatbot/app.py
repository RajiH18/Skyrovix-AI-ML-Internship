from flask import Flask, render_template, request, redirect, url_for, session
import joblib
import json
import hashlib
import os
import uuid
import re
import ast
import operator as op
import random
from datetime import datetime

app = Flask(__name__)

# Secret key for Flask sessions
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "skyrovix-chatbot-secret-key")


# =========================================================
# LOAD ML MODEL
# =========================================================

model = joblib.load("models/chatbot_model.pkl")

vectorizer = joblib.load("models/tfidf_vectorizer.pkl")


# =========================================================
# LOAD INTENTS
# =========================================================

with open("data/intents.json", "r", encoding="utf-8") as file:
    intents_data = json.load(file)


# =========================================================
# CHATBOT FUNCTIONS
# =========================================================

# Safe operators used for simple arithmetic questions.
SAFE_OPERATORS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Mod: op.mod,
    ast.Pow: op.pow,
    ast.USub: op.neg,
    ast.UAdd: op.pos,
}


def _safe_eval(node):
    """Evaluate a simple arithmetic AST without using eval()."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPERATORS:
        return SAFE_OPERATORS[type(node.op)](_safe_eval(node.operand))

    if isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPERATORS:
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)

        # Prevent unnecessarily huge calculations.
        if abs(left) > 10**12 or abs(right) > 10**12:
            raise ValueError("Number too large")

        return SAFE_OPERATORS[type(node.op)](left, right)

    raise ValueError("Unsupported expression")


def format_number(value):
    """Return a clean number for chatbot responses."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))

    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".")

    return str(value)


def solve_aptitude(message):
    """
    Handle common aptitude/calculation questions before ML intent prediction.
    Returns None when the question is not a supported calculation.
    """
    text = message.lower().strip()

    # 20% of 250
    match = re.search(
        r"(\d+(?:\.\d+)?)\s*%\s*(?:of)\s*(\d+(?:\.\d+)?)",
        text,
    )
    if match:
        percentage = float(match.group(1))
        number = float(match.group(2))
        answer = (percentage / 100) * number
        return (
            f"**Answer: {format_number(answer)}**\n\n"
            f"{format_number(percentage)}% of {format_number(number)} "
            f"= ({format_number(percentage)} / 100) × {format_number(number)} "
            f"= {format_number(answer)}"
        )

    # If 20% of a number is 50, find the number.
    match = re.search(
        r"(?:if\s*)?(\d+(?:\.\d+)?)\s*%\s*of\s*(?:a\s+)?(?:number|num)\s*(?:is|=)\s*(\d+(?:\.\d+)?)",
        text,
    )
    if match:
        percentage = float(match.group(1))
        result = float(match.group(2))
        if percentage != 0:
            answer = result / (percentage / 100)
            return (
                f"**Answer: {format_number(answer)}**\n\n"
                f"{format_number(percentage)}% × Number = {format_number(result)}\n"
                f"Number = {format_number(result)} ÷ {format_number(percentage / 100)}\n"
                f"Number = **{format_number(answer)}**"
            )

    # Average of 10, 20, 30 or 10 20 30.
    if "average" in text or "mean" in text:
        number_text = re.search(r"(?:of|is|=)\s*([\d\s,\.]+)", text)
        if number_text:
            raw_numbers = re.findall(r"\d+(?:\.\d+)?", number_text.group(1))
            if len(raw_numbers) >= 2:
                numbers = [float(n) for n in raw_numbers]
                answer = sum(numbers) / len(numbers)
                return (
                    f"**Answer: {format_number(answer)}**\n\n"
                    f"Average = ({' + '.join(format_number(n) for n in numbers)}) "
                    f"÷ {len(numbers)} = {format_number(answer)}"
                )

    # Simple arithmetic such as "calculate 25 + 35".
    expression_match = re.search(
        r"(?:calculate|compute|solve|what\s+is|find)\s*[:=]?\s*"
        r"([\d\s\.\+\-\*\/\%\(\)]+)\s*\??$",
        text,
    )

    if expression_match:
        expression = expression_match.group(1).strip()
        if any(char.isdigit() for char in expression) and any(
            char in expression for char in "+-*/%"
        ):
            try:
                tree = ast.parse(expression, mode="eval")
                answer = _safe_eval(tree)
                return (
                    f"**Answer: {format_number(answer)}**\n\n"
                    f"{expression} = {format_number(answer)}"
                )
            except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
                pass

    return None


# Useful fallback explanations for common student/placement questions.
KNOWLEDGE_RESPONSES = {
    "python": (
        "**Python** is a high-level, interpreted programming language known for "
        "its simple syntax and large collection of libraries.\n\n"
        "**Common uses:** AI/ML, web development, automation, data analysis, and scripting."
    ),
    "java": (
        "**Java** is an object-oriented, platform-independent programming language.\n\n"
        "It is widely used for backend development, enterprise applications, Android-related "
        "development, and competitive programming."
    ),
    "oops": (
        "**OOP (Object-Oriented Programming)** organizes programs around objects and classes.\n\n"
        "The four main concepts are **Encapsulation, Inheritance, Polymorphism, and Abstraction**."
    ),
    "polymorphism": (
        "**Polymorphism** means one interface or method can have different implementations.\n\n"
        "In Java, it is commonly achieved through **method overloading** and **method overriding**."
    ),
    "encapsulation": (
        "**Encapsulation** means bundling data and methods inside a class and controlling access "
        "to the data, commonly using private fields and public methods."
    ),
    "inheritance": (
        "**Inheritance** allows one class to acquire properties and behavior from another class.\n\n"
        "In Java, it is commonly implemented using the `extends` keyword."
    ),
    "sql": (
        "**SQL (Structured Query Language)** is used to store, retrieve, update, and manage data "
        "in relational databases.\n\n"
        "Common commands include **SELECT, INSERT, UPDATE, DELETE, CREATE, and ALTER**."
    ),
    "dbms": (
        "**DBMS** is software used to create, store, organize, and manage data in databases.\n\n"
        "Examples include MySQL, PostgreSQL, Oracle Database, and SQL Server."
    ),
    "html": (
        "**HTML (HyperText Markup Language)** defines the structure of a web page using elements "
        "such as headings, paragraphs, links, images, forms, and tables."
    ),
    "css": (
        "**CSS (Cascading Style Sheets)** controls the appearance of web pages, including colors, "
        "spacing, layouts, fonts, borders, and responsive design."
    ),
    "javascript": (
        "**JavaScript** is a programming language commonly used to make web pages interactive.\n\n"
        "It can also be used for backend development with environments such as Node.js."
    ),
    "http": (
        "**HTTP** is a protocol used for communication between clients and web servers. "
        "Common methods include GET, POST, PUT, PATCH, and DELETE."
    ),
    "https": (
        "**HTTPS** is HTTP protected using TLS encryption. It helps protect data exchanged "
        "between a client and a web server from interception or modification."
    ),
    "tcp": (
        "**TCP (Transmission Control Protocol)** is a connection-oriented transport protocol. "
        "It provides reliable, ordered delivery of data and includes mechanisms such as retransmission."
    ),
    "os": (
        "**Operating System (OS)** is system software that manages hardware and provides services "
        "for applications. Examples include Windows, Linux, macOS, Android, and iOS."
    ),
    "machine learning": (
        "**Machine Learning (ML)** is a branch of AI where systems learn patterns from data to "
        "make predictions or decisions. Common types include supervised, unsupervised, and reinforcement learning."
    ),
}


def get_context_text(current_chat):
    """Get the most recent user message for simple follow-up understanding."""
    if not current_chat:
        return ""

    for message in reversed(current_chat.get("messages", [])):
        if message.get("role") == "user":
            return message.get("content", "")

    return ""


def is_follow_up(message):
    """Detect short/context-dependent follow-up questions."""
    text = message.lower().strip()
    follow_up_starters = (
        "why", "how", "what about", "and", "also", "then", "this", "that",
        "it", "explain more", "more details", "example", "give an example",
    )
    return len(text.split()) <= 8 or text.startswith(follow_up_starters)


def predict_intent(message):
    """Predict intent and return (intent, confidence)."""
    message_vector = vectorizer.transform([message])
    predicted_intent = model.predict(message_vector)[0]

    confidence = None

    try:
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(message_vector)[0]
            confidence = float(max(probabilities))
    except Exception:
        confidence = None

    return predicted_intent, confidence


def get_response(intent, user_message=""):
    """Return a response for the predicted intent."""
    matching_items = [
        item for item in intents_data.get("intents", [])
        if item.get("tag") == intent
    ]

    if matching_items:
        responses = matching_items[0].get("responses", [])
        if responses:
            return random.choice(responses)

    return None


def knowledge_fallback(message):
    """Return a useful response for common topics when the ML model has no answer."""
    text = message.lower()

    # Check specific concepts before broad language names.
    ordered_keys = [
        "polymorphism", "encapsulation", "inheritance", "machine learning",
        "javascript", "https", "http", "python", "java", "oops", "sql",
        "dbms", "html", "css", "tcp", "os",
    ]

    for key in ordered_keys:
        if key in text:
            return KNOWLEDGE_RESPONSES[key]

    return None


def generate_response(user_message, current_chat):
    """Generate a better response using conversation, calculations, ML and fallbacks."""

    # 0. Handle simple conversational messages before ML prediction.
    # These should not be treated as unknown technical questions.
    normalized = re.sub(r"[^a-z0-9\s]", "", user_message.lower()).strip()

    if normalized in {"ok", "okay", "k", "alright", "fine", "got it", "understood", "sure"}:
        return random.choice([
            "You're welcome! 😊 Ask me anything whenever you're ready.",
            "Sure! 😊 What would you like to learn next?",
            "Got it! 👍 You can ask me a Python, Java, SQL, AI/ML, aptitude, or programming question.",
            "Okay! 😊 I'm ready for your next question."
        ])

    if normalized in {"hi", "hello", "hey", "hii", "hiii", "good morning", "good afternoon", "good evening"}:
        return random.choice([
            "Hello! 👋 How can I help you today?",
            "Hi! 😊 What would you like to learn or ask?",
            "Hey! 👋 I'm ready to help with your questions."
        ])

    if normalized in {"thanks", "thank you", "thankyou", "thx", "ty"}:
        return random.choice([
            "You're welcome! 😊",
            "Happy to help! 👍",
            "You're welcome! Ask me another question anytime. 😊"
        ])

    # 1. Handle calculations before the intent classifier.
    aptitude_response = solve_aptitude(user_message)
    if aptitude_response:
        return aptitude_response

    # 2. Build context for short follow-up questions.
    previous_user_message = get_context_text(current_chat)
    prediction_text = user_message

    if previous_user_message and is_follow_up(user_message):
        prediction_text = previous_user_message + " " + user_message

    # 3. ML intent prediction.
    try:
        predicted_intent, confidence = predict_intent(prediction_text)
        bot_response = get_response(predicted_intent, user_message)

        # If confidence is available and is very low, prefer a useful fallback.
        if bot_response and (confidence is None or confidence >= 0.25):
            return bot_response
    except Exception:
        pass

    # 4. Topic-based fallback.
    fallback_response = knowledge_fallback(user_message)
    if fallback_response:
        return fallback_response

    # 5. Helpful fallback instead of "I cannot provide an answer".
    return (
        "I'm not fully sure about that yet, but I can help you with **Python, Java, "
        "SQL/DBMS, HTML/CSS/JavaScript, AI/ML, networking, operating systems, "
        "aptitude, and basic programming questions**.\n\n"
        "Try asking the question in a little more detail."
    )


# =========================================================
# PASSWORD HASHING
# =========================================================

def hash_password(password):

    return hashlib.sha256(password.encode()).hexdigest()


# =========================================================
# USER FUNCTIONS
# =========================================================

def load_users():

    try:

        with open("users.json", "r") as file:
            return json.load(file)

    except FileNotFoundError:

        return []


def save_users(users):

    with open("users.json", "w") as file:
        json.dump(users, file, indent=4)


# =========================================================
# CHAT HISTORY FUNCTIONS
# =========================================================

def get_history_file(username):

    return f"chat_histories/{username}.json"


def create_chat_folder():

    if not os.path.exists("chat_histories"):

        os.makedirs("chat_histories")


def make_chat_title(message):

    title = " ".join(message.strip().split())

    if len(title) > 35:

        title = title[:35].rstrip() + "..."

    return title


def load_chat_history(username):

    create_chat_folder()

    file_path = get_history_file(username)

    try:

        with open(file_path, "r") as file:
            data = json.load(file)

    except FileNotFoundError:

        return []


    # =====================================================
    # MIGRATE OLD CHAT HISTORY FORMAT
    # =====================================================

    if (
        isinstance(data, list)
        and len(data) > 0
        and isinstance(data[0], dict)
        and "messages" not in data[0]
    ):

        messages = []

        for item in data:

            messages.append({
                "role": "user",
                "content": item.get("user", ""),
                "timestamp": item.get("timestamp", "")
            })

            messages.append({
                "role": "bot",
                "content": item.get("bot", ""),
                "timestamp": item.get("timestamp", "")
            })


        first_message = ""

        if messages:

            first_message = messages[0]["content"]


        conversation = {

            "id": uuid.uuid4().hex,

            "title": (
                make_chat_title(first_message)
                if first_message
                else "Previous Chat"
            ),

            "created_at": (
                messages[0]["timestamp"]
                if messages
                else datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
            ),

            "messages": messages

        }


        new_data = [conversation]

        save_chat_history(username, new_data)

        return new_data


    return data


def save_chat_history(username, history):

    create_chat_folder()

    file_path = get_history_file(username)

    with open(file_path, "w") as file:

        json.dump(history, file, indent=4)


# =========================================================
# CONVERSATION FUNCTIONS
# =========================================================

def create_conversation(username):

    history = load_chat_history(username)


    conversation = {

        "id": uuid.uuid4().hex,

        "title": "New Chat",

        "created_at": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),

        "messages": []

    }


    history.append(conversation)

    save_chat_history(username, history)


    session["current_chat_id"] = conversation["id"]


    return conversation


def get_current_conversation(history):

    current_chat_id = session.get("current_chat_id")


    # Find selected conversation

    if current_chat_id:

        for conversation in history:

            if conversation["id"] == current_chat_id:

                return conversation


    # Otherwise use latest conversation

    if history:

        conversation = history[-1]

        session["current_chat_id"] = conversation["id"]

        return conversation


    return None


# =========================================================
# HOME
# =========================================================

@app.route("/")
def home():

    if "username" not in session:

        return redirect(url_for("login"))


    username = session["username"]

    conversations = load_chat_history(username)


    # Create first conversation if none exists

    if not conversations:

        create_conversation(username)

        conversations = load_chat_history(username)


    current_chat = get_current_conversation(conversations)


    return render_template(

        "index.html",

        username=username,

        conversations=conversations,

        current_chat=current_chat

    )


# =========================================================
# REGISTER
# =========================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        username = request.form["username"]

        password = request.form["password"]


        users = load_users()


        for user in users:

            if user["username"] == username:

                return "Username already exists!"


        hashed_password = hash_password(password)


        users.append({

            "username": username,

            "password": hashed_password

        })


        save_users(users)


        return redirect(url_for("login"))


    return render_template("register.html")


# =========================================================
# LOGIN
# =========================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form["username"]

        password = request.form["password"]


        users = load_users()

        hashed_password = hash_password(password)


        for user in users:

            if (
                user["username"] == username
                and user["password"] == hashed_password
            ):

                session["username"] = username

                session.pop("current_chat_id", None)

                return redirect(url_for("home"))


        return "Invalid username or password!"


    return render_template("login.html")


# =========================================================
# LOGOUT
# =========================================================

@app.route("/logout")
def logout():

    session.pop("username", None)

    session.pop("current_chat_id", None)

    return redirect(url_for("login"))


# =========================================================
# NEW CHAT
# =========================================================

@app.route("/new-chat")
def new_chat():

    if "username" not in session:

        return redirect(url_for("login"))


    username = session["username"]


    create_conversation(username)


    return redirect(url_for("home"))


# =========================================================
# OPEN OLD CHAT
# =========================================================

@app.route("/chat/<chat_id>")
def open_chat(chat_id):

    if "username" not in session:

        return redirect(url_for("login"))


    username = session["username"]

    conversations = load_chat_history(username)


    for conversation in conversations:

        if conversation["id"] == chat_id:

            session["current_chat_id"] = chat_id

            return redirect(url_for("home"))


    return "Chat not found!", 404


# =========================================================
# DELETE CHAT
# =========================================================

@app.route("/delete-chat/<chat_id>")
def delete_chat(chat_id):

    if "username" not in session:

        return redirect(url_for("login"))


    username = session["username"]

    conversations = load_chat_history(username)


    # Store currently opened chat
    current_chat_id = session.get("current_chat_id")


    # Remove selected conversation
    updated_conversations = [

        conversation

        for conversation in conversations

        if conversation["id"] != chat_id

    ]


    # Check whether anything was actually deleted
    if len(updated_conversations) == len(conversations):

        return "Chat not found!", 404


    # Save remaining conversations
    save_chat_history(
        username,
        updated_conversations
    )


    # If the deleted chat was currently open,
    # select another conversation.
    if current_chat_id == chat_id:

        if updated_conversations:

            # Open the newest remaining conversation

            session["current_chat_id"] = (
                updated_conversations[-1]["id"]
            )

        else:

            # No conversations remain.
            # Create a fresh conversation.

            create_conversation(username)


    return redirect(url_for("home"))


# =========================================================
# CHAT
# =========================================================

@app.route("/chat", methods=["POST"])
def chat():

    if "username" not in session:

        return "Please login first!", 401


    username = session["username"]

    user_message = request.form["message"].strip()


    if not user_message:

        return "Please enter a message.", 400


    # Load conversations

    conversations = load_chat_history(username)


    # Get current conversation

    current_chat = get_current_conversation(
        conversations
    )


    # Create conversation if necessary

    if current_chat is None:

        current_chat = create_conversation(username)

        conversations = load_chat_history(username)

        current_chat = get_current_conversation(
            conversations
        )


    # =====================================================
    # RESPONSE GENERATION
    # =====================================================

    bot_response = generate_response(
        user_message,
        current_chat
    )


    # =====================================================
    # TIMESTAMP
    # =====================================================

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )


    # =====================================================
    # CHAT TITLE
    # =====================================================

    if (
        len(current_chat["messages"]) == 0
        and current_chat["title"] == "New Chat"
    ):

        current_chat["title"] = make_chat_title(
            user_message
        )


    # =====================================================
    # USER MESSAGE
    # =====================================================

    current_chat["messages"].append({

        "role": "user",

        "content": user_message,

        "timestamp": timestamp

    })


    # =====================================================
    # BOT MESSAGE
    # =====================================================

    current_chat["messages"].append({

        "role": "bot",

        "content": bot_response,

        "timestamp": timestamp

    })


    # Save conversation

    save_chat_history(
        username,
        conversations
    )


    return bot_response


# =========================================================
# START APPLICATION
# =========================================================

if __name__ == "__main__":

    app.run(debug=True)
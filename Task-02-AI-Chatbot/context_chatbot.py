from datetime import datetime
import json
try:
    with open("chat_history.json", "r") as file:
        chat_history = json.load(file)
except FileNotFoundError:
    chat_history = []

while True:
    user_message = input("You: ")

    if user_message.lower() == "exit":
        with open("chat_history.json", "w") as file:
              json.dump(chat_history, file, indent=4)
        break

    if user_message.lower() == "hello":
        bot_response = "Hello! How can I help you?"

    elif user_message.lower() == "what courses do you offer?":
        bot_response = "We offer Python, Machine Learning and AI courses."

    elif user_message.lower() == "how long is the course?":
        bot_response = "The course duration depends on the selected course."

    elif user_message.lower() == "how long is it?":
        if len(chat_history) > 0 and "courses" in chat_history[-1]["user"].lower():
            bot_response = "The course duration depends on the selected course."
        else:
            bot_response = "Could you tell me which course you mean?"

    else:
        bot_response = "Sorry, I don't understand."

    print("Bot:", bot_response)

    chat_history.append({
          "user": user_message,
          "bot": bot_response,
          "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

print("\nChat History:")

for message in chat_history:
    print(message)
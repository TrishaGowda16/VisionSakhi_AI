from chatbot import get_chatbot_response

print("\n===== VisionSakhi AI Chatbot Test =====")

while True:
    message = input("\nYou: ")

    if message.lower() == "exit":
        print("Chatbot test ended.")
        break

    response = get_chatbot_response(message)

    print("\nVisionSakhi Assistant:", response)
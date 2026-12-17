
document.addEventListener("DOMContentLoaded", function () {

    const toggleButton = document.getElementById("chatbot-toggle");
    const closeButton = document.getElementById("chatbot-close");
    const clearButton = document.getElementById("chatbot-clear");

    const chatWindow = document.getElementById("chatbot-window");
    const messagesContainer = document.getElementById("chatbot-messages");

    const chatInput = document.getElementById("chatbot-input");
    const sendButton = document.getElementById("chatbot-send");

    const suggestionButtons = document.querySelectorAll(".suggestion-btn");

    let chatHistory = [];
    let isWaiting = false;

    // Open chatbot
    toggleButton.addEventListener("click", function () {
        chatWindow.classList.toggle("chatbot-hidden");

        if (!chatWindow.classList.contains("chatbot-hidden")) {
            chatInput.focus();
        }
    });

    // Close chatbot
    closeButton.addEventListener("click", function () {
        chatWindow.classList.add("chatbot-hidden");
    });

    // Display messages safely
    function addMessage(message, sender) {

        const messageRow = document.createElement("div");
        messageRow.className =
            sender === "user" ? "user-message" : "bot-message";

        const avatar = document.createElement("div");
        avatar.className = "message-avatar";
        avatar.textContent = sender === "user" ? "👤" : "👁️";

        const content = document.createElement("div");
        content.className = "message-content";

        // textContent prevents HTML/script injection
        content.textContent = message;

        messageRow.appendChild(avatar);
        messageRow.appendChild(content);

        messagesContainer.appendChild(messageRow);

        messagesContainer.scrollTop = messagesContainer.scrollHeight;
    }

    // Send message to Flask backend
    async function sendMessage(message) {

        message = message.trim();

        if (!message || isWaiting) {
            return;
        }

        isWaiting = true;
        sendButton.disabled = true;

        addMessage(message, "user");

        chatInput.value = "";

        const previousHistory = [...chatHistory];

        chatHistory.push({
            role: "user",
            content: message
        });

        const loadingMessage = document.createElement("div");
        loadingMessage.className = "bot-message";
        loadingMessage.textContent = "VisionSakhi Assistant is typing...";

        messagesContainer.appendChild(loadingMessage);
        messagesContainer.scrollTop = messagesContainer.scrollHeight;

        try {

            const response = await fetch("/chatbot", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    message: message,
                    history: previousHistory.slice(-8)
                })
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || "Unable to contact chatbot.");
            }

            if (!data.response) {
                throw new Error("The chatbot returned an empty response.");
            }

            loadingMessage.remove();

            addMessage(data.response, "bot");

            chatHistory.push({
                role: "assistant",
                content: data.response
            });

            chatHistory = chatHistory.slice(-8);

        } catch (error) {

            loadingMessage.remove();

            // Remove the failed user message from conversation history
            chatHistory = previousHistory;

            addMessage(
                "Sorry! I'm unable to connect right now. Please try again.",
                "bot"
            );

            console.error("Chatbot Error:", error);

        } finally {

            isWaiting = false;
            sendButton.disabled = false;
            chatInput.focus();

        }
    }

    // Send button
    sendButton.addEventListener("click", function () {
        sendMessage(chatInput.value);
    });

    // Enter key
    chatInput.addEventListener("keydown", function (event) {

        if (event.key === "Enter") {
            event.preventDefault();
            sendMessage(chatInput.value);
        }

    });

    // Suggested questions
    suggestionButtons.forEach(function (button) {

        button.addEventListener("click", function () {
            sendMessage(button.textContent);
        });

    });

    // Clear conversation
    clearButton.addEventListener("click", function () {

        if (isWaiting) {
            return;
        }

        chatHistory = [];

        messagesContainer.innerHTML = "";

        addMessage(
            "Hello! 👋 Welcome to VisionSakhi AI. I'm your virtual eye-health assistant. How can I help you today?",
            "bot"
        );

    });

});

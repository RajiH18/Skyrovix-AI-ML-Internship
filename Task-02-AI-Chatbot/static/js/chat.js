/* =========================================================
   AI CHATBOT - CHAT JAVASCRIPT
========================================================= */


/* =========================================================
   ELEMENTS
========================================================= */

const chatForm = document.getElementById("chat-form");

const messageInput = document.getElementById("message");

const chatBox = document.getElementById("chat-box");

const sendButton = document.getElementById("send-button");


/* =========================================================
   SETTINGS
========================================================= */

/*
   The chatbot will take at least 10 seconds
   before showing the response.
*/

const BOT_RESPONSE_DELAY = 10000;


/* =========================================================
   SCROLL TO BOTTOM
========================================================= */

function scrollToBottom() {

    chatBox.scrollTo({
        top: chatBox.scrollHeight,
        behavior: "smooth"
    });

}


/* =========================================================
   REMOVE WELCOME SCREEN
========================================================= */

function removeWelcomeScreen() {

    const welcomeSection =
        chatBox.querySelector(".welcome-section");


    if (welcomeSection) {

        welcomeSection.remove();

    }

}


/* =========================================================
   ADD USER MESSAGE
========================================================= */

function addUserMessage(message) {

    const row = document.createElement("div");

    row.className = "message-row user-row";


    /* -------------------------
       Message bubble
    ------------------------- */

    const bubble = document.createElement("div");

    bubble.className = "message user-message";


    /* -------------------------
       Header
    ------------------------- */

    const header = document.createElement("div");

    header.className = "message-header";


    const name = document.createElement("span");

    name.className = "message-name";

    name.textContent = "You";


    header.appendChild(name);


    /* -------------------------
       Message text
    ------------------------- */

    const text = document.createElement("div");

    text.className = "message-text";

    text.textContent = message;


    /* -------------------------
       Add to bubble
    ------------------------- */

    bubble.appendChild(header);

    bubble.appendChild(text);


    /* -------------------------
       User avatar
    ------------------------- */

    const avatar = document.createElement("div");

    avatar.className =
        "message-avatar user-avatar-small";

    avatar.textContent = "👤";


    /* -------------------------
       Add everything to row
    ------------------------- */

    row.appendChild(bubble);

    row.appendChild(avatar);


    chatBox.appendChild(row);


    scrollToBottom();

}


/* =========================================================
   SHOW TYPING INDICATOR
========================================================= */

function showTypingIndicator() {

    /* Remove an existing indicator if any */

    const existing =
        document.getElementById("typing-indicator");


    if (existing) {

        existing.remove();

    }


    /* -------------------------
       Main row
    ------------------------- */

    const row = document.createElement("div");

    row.className = "message-row bot-row";

    row.id = "typing-indicator";


    /* -------------------------
       Bot avatar
    ------------------------- */

    const avatar = document.createElement("div");

    avatar.className =
        "message-avatar bot-avatar";

    avatar.textContent = "🤖";


    /* -------------------------
       Typing bubble
    ------------------------- */

    const bubble = document.createElement("div");

    bubble.className = "message bot-message";


    /* -------------------------
       Header
    ------------------------- */

    const header = document.createElement("div");

    header.className = "message-header";


    const name = document.createElement("span");

    name.className = "message-name";

    name.textContent = "AI Chatbot";


    const badge = document.createElement("span");

    badge.className = "ai-badge";

    badge.textContent = "AI";


    header.appendChild(name);

    header.appendChild(badge);


    /* -------------------------
       Typing text
    ------------------------- */

    const typingText = document.createElement("div");

    typingText.className = "message-text";

    typingText.innerHTML =
        '<span class="typing-label">Thinking</span> ' +
        '<span class="typing-dots">' +
        '<span></span>' +
        '<span></span>' +
        '<span></span>' +
        '</span>';


    /* -------------------------
       Build bubble
    ------------------------- */

    bubble.appendChild(header);

    bubble.appendChild(typingText);


    /* -------------------------
       Build row
    ------------------------- */

    row.appendChild(avatar);

    row.appendChild(bubble);


    chatBox.appendChild(row);


    scrollToBottom();

}


/* =========================================================
   REMOVE TYPING INDICATOR
========================================================= */

function hideTypingIndicator() {

    const typingIndicator =
        document.getElementById("typing-indicator");


    if (typingIndicator) {

        typingIndicator.remove();

    }

}


/* =========================================================
   ADD BOT MESSAGE
========================================================= */

function addBotMessage(message) {

    const row = document.createElement("div");

    row.className = "message-row bot-row";


    /* -------------------------
       Bot avatar
    ------------------------- */

    const avatar = document.createElement("div");

    avatar.className =
        "message-avatar bot-avatar";

    avatar.textContent = "🤖";


    /* -------------------------
       Bot bubble
    ------------------------- */

    const bubble = document.createElement("div");

    bubble.className = "message bot-message";


    /* -------------------------
       Header
    ------------------------- */

    const header = document.createElement("div");

    header.className = "message-header";


    const name = document.createElement("span");

    name.className = "message-name";

    name.textContent = "AI Chatbot";


    const badge = document.createElement("span");

    badge.className = "ai-badge";

    badge.textContent = "AI";


    header.appendChild(name);

    header.appendChild(badge);


    /* -------------------------
       Response text
    ------------------------- */

    const text = document.createElement("div");

    text.className = "message-text";

    text.textContent = message;


    /* -------------------------
       Build bubble
    ------------------------- */

    bubble.appendChild(header);

    bubble.appendChild(text);


    /* -------------------------
       Build row
    ------------------------- */

    row.appendChild(avatar);

    row.appendChild(bubble);


    chatBox.appendChild(row);


    scrollToBottom();

}


/* =========================================================
   SEND MESSAGE
========================================================= */

async function sendMessage(message) {

    message = message.trim();


    if (message === "") {

        return;

    }


    /* Prevent multiple messages at once */

    if (sendButton.disabled) {

        return;

    }


    /* -------------------------
       Remove welcome screen
    ------------------------- */

    removeWelcomeScreen();


    /* -------------------------
       Show user message
    ------------------------- */

    addUserMessage(message);


    /* -------------------------
       Clear input
    ------------------------- */

    messageInput.value = "";


    /* -------------------------
       Disable controls
    ------------------------- */

    messageInput.disabled = true;

    sendButton.disabled = true;


    /* -------------------------
       Show typing indicator
    ------------------------- */

    showTypingIndicator();


    /* =====================================================
       START 10 SECOND TIMER
    ===================================================== */

    const startTime = Date.now();


    let botResponse;


    try {

        /* -------------------------
           Send request to Flask
        ------------------------- */

        const formData = new FormData();

        formData.append("message", message);


        const response = await fetch("/chat", {
            method: "POST",
            body: formData
        });


        if (!response.ok) {

            throw new Error(
                "Server returned an error."
            );

        }


        botResponse = await response.text();


    } catch (error) {

        console.error(
            "Chat error:",
            error
        );


        botResponse =
            "Sorry, something went wrong. Please try again.";

    }


    /* =====================================================
       MAKE SURE TOTAL WAIT IS AT LEAST 10 SECONDS
    ===================================================== */

    const elapsedTime =
        Date.now() - startTime;


    const remainingTime =
        BOT_RESPONSE_DELAY - elapsedTime;


    if (remainingTime > 0) {

        await new Promise(
            function(resolve) {

                setTimeout(
                    resolve,
                    remainingTime
                );

            }
        );

    }


    /* -------------------------
       Remove typing indicator
    ------------------------- */

    hideTypingIndicator();


    /* -------------------------
       Show bot response
    ------------------------- */

    addBotMessage(botResponse);


    /* -------------------------
       Enable controls
    ------------------------- */

    messageInput.disabled = false;

    sendButton.disabled = false;


    /* -------------------------
       Focus input
    ------------------------- */

    messageInput.focus();

}


/* =========================================================
   FORM SUBMISSION
========================================================= */

chatForm.addEventListener(
    "submit",
    function(event) {

        event.preventDefault();


        const message =
            messageInput.value.trim();


        if (message === "") {

            return;

        }


        sendMessage(message);

    }
);


/* =========================================================
   SUGGESTION BUTTONS
========================================================= */

function sendSuggestion(message) {

    if (sendButton.disabled) {

        return;

    }


    sendMessage(message);

}


/* =========================================================
   ENTER KEY
========================================================= */

messageInput.addEventListener(
    "keydown",
    function(event) {

        if (
            event.key === "Enter" &&
            !event.shiftKey
        ) {

            event.preventDefault();


            if (!sendButton.disabled) {

                chatForm.requestSubmit();

            }

        }

    }
);


/* =========================================================
   PAGE LOAD
========================================================= */

window.addEventListener(
    "load",
    function() {

        scrollToBottom();

        messageInput.focus();

    }
);
"""Run:  python app.py   then open http://127.0.0.1:5001   (Phase 1 uses port 5000)"""
import os
from flask import Flask, jsonify, render_template, request, session
from dialogue import Bot

app = Flask(__name__)
app.secret_key = os.urandom(16)
bots = {}       # one Bot for each chat


def get_bot(chat, history, info):
    """Find the Bot of this chat. For an old chat, build its memory again from the saved questions."""
    if 'id' not in session:
        session['id'] = os.urandom(8).hex()
    key = (session['id'], chat)
    if key not in bots:
        bot = Bot()
        if isinstance(info, dict):
            bot.load(info)
        for text in history if isinstance(history, list) else []:
            bot.reply(str(text)[:300])
        bots[key] = bot
    return bots[key]


@app.route('/')
def home():
    # Phase 1 can open this page with ?grade=3&edema=1&image=clear
    values = {k: int(v) if v.isdecimal() and len(v) < 4 else v for k, v in request.args.items()}
    return render_template('index.html', info=Bot().load(values))


@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}
    text = str(data.get('message') or '')[:300]
    if not text.strip():
        return jsonify(reply='Please type a question.')
    bot = get_bot(str(data.get('chat', '')), data.get('history'), data.get('info'))
    reply = bot.reply(text)
    proof = bot.why() if bot.result and bot.intent != 'why' else ''
    return jsonify(reply=reply, can_explain=bot.result is not None, why=proof, next=bot.next_questions(),
                   intent=bot.intent or 'not understood')


if __name__ == '__main__':
    app.run(port=5001)

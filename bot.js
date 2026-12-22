import { readFileSync } from 'node:fs';

const CFG = JSON.parse(readFileSync('./config.json', 'utf8'));
const VPS = JSON.parse(readFileSync('./config.vps.json', 'utf8'));
const ENGINE = VPS.engine_url;

async function tg(method, body) {
  const res = await fetch(`https://api.telegram.org/bot${VPS.bot_token}/${method}`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(120000),
  });
  const r = await res.json();
  if (!r.ok) throw new Error(`${method}: ${r.description}`);
  return r.result;
}

async function engine(path, body) {
  const res = await fetch(`${ENGINE}${path}`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body || {}),
    signal: AbortSignal.timeout(180000),
  });
  if (!res.ok) throw new Error(`engine ${path}: ${res.status}`);
  return res.json();
}

async function engineGet(path) {
  const res = await fetch(`${ENGINE}${path}`, { signal: AbortSignal.timeout(15000) });
  if (!res.ok) throw new Error(`engine ${path}: ${res.status}`);
  return res.json();
}

const busy = new Set();

function keyboard() {
  return {
    inline_keyboard: [
      [{ text: '👍 Akurat', callback_data: 'act:good' }, { text: '👎 Koreksi', callback_data: 'act:bad' }],
      [{ text: '📊 Status', callback_data: 'act:status' }, { text: '🧠 Evaluasi', callback_data: 'act:eval' }],
    ],
  };
}

async function handleText(update) {
  const msg = update.message;
  if (!msg || !msg.text) return;
  const chatId = msg.chat.id;
  const userId = String(msg.from.id);
  const text = msg.text.trim();

  if (busy.has(userId)) return tg('sendMessage', { chat_id: chatId, text: '⏳ Tunggu.' });
  busy.add(userId);

  try {
    await tg('sendChatAction', { chat_id: chatId, action: 'typing' });
    const r = await engine('/chat', { user_id: userId, message: text });
    let reply = (r.reply || '').trim() || '(belum ada jawaban)';
    if (r.sources && r.sources.length) {
      reply += `\n\n📚 Sumber: ${[...new Set(r.sources)].join(', ')}`;
    }
    await tg('sendMessage', {
      chat_id: chatId,
      text: reply,
      reply_markup: keyboard(),
    });
  } catch (e) {
    console.error('handler:', e);
    await tg('sendMessage', { chat_id: chatId, text: '⚠️ ' + e.message }).catch(() => {});
  } finally {
    busy.delete(userId);
  }
}

async function handleCallback(update) {
  const cb = update.callback_query;
  if (!cb) return;
  const chatId = cb.message.chat.id;
  const userId = String(cb.from.id);
  const action = cb.data.split(':')[1];
  await tg('answerCallbackQuery', { callback_query_id: cb.id }).catch(() => {});

  try {
    if (action === 'status') {
      const s = await engineGet('/status');
      await tg('sendMessage', {
        chat_id: chatId,
        text: [
          '📊 SA Star core-1',
          `Params: ${s.params.toLocaleString()}`,
          `Step: ${s.step}`,
          `Vocab: ${s.vocab}`,
          `Fakta: ${s.facts}`,
          `Chunks: ${s.chunks}`,
          `Curated: ${s.curated_pairs}`,
          `Pending: ${s.pending}`,
        ].join('\n'),
      });
    } else if (action === 'eval') {
      const ev = await engine('/eval', {});
      await tg('sendMessage', {
        chat_id: chatId,
        text: `🧪 Evaluasi: ${ev.passed}/${ev.total} lolos\n` +
          ev.details.map((d) => `${d.ok ? '✅' : '❌'} ${d.name}`).join('\n'),
      });
    } else if (action === 'good') {
      const replyText = cb.message.text || '';
      await engine('/feedback', {
        user_id: userId,
        user_msg: 'feedback',
        ai_msg: replyText,
        rating: 1,
      });
      await tg('sendMessage', { chat_id: chatId, text: '👍 Disimpan ke data kurasi.' });
    } else if (action === 'bad') {
      await engine('/feedback', {
        user_id: userId,
        user_msg: 'feedback',
        ai_msg: cb.message.text || '',
        rating: -1,
      });
      await tg('sendMessage', { chat_id: chatId, text: '👎 Dicatat, tidak dimasukkan ke training.' });
    }
  } catch (e) {
    console.error('cb:', e);
  }
}

async function poll() {
  let offset = 0;
  while (true) {
    try {
      const updates = await tg('getUpdates', {
        offset,
        timeout: 30,
        allowed_updates: ['message', 'callback_query'],
      });
      for (const u of updates) {
        offset = u.update_id + 1;
        if (u.callback_query) handleCallback(u).catch((e) => console.error('cb:', e.message));
        else handleText(u).catch((e) => console.error('txt:', e.message));
      }
    } catch (e) {
      console.error('poll:', e.message);
      await new Promise((r) => setTimeout(r, 3000));
    }
  }
}

console.log('🚀 Bot SA Star core-1 starting...');
poll().catch((e) => { console.error('fatal:', e); process.exit(1); });

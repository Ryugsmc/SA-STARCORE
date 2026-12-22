import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { execSync } from 'node:child_process';

const CFG = JSON.parse(readFileSync('./config.json', 'utf8'));
const VPS = JSON.parse(readFileSync('./config.vps.json', 'utf8'));
const ENGINE = VPS.engine_url;
const REPO_DIR = process.cwd();

function loadData() {
  if (existsSync(CFG.data_file)) {
    return JSON.parse(readFileSync(CFG.data_file, 'utf8'));
  }
  return { pairs: [], facts: [] };
}

function saveData(data) {
  writeFileSync(CFG.data_file, JSON.stringify(data));
}

function checkUpdate() {
  try {
    execSync('git fetch origin main', { cwd: REPO_DIR, stdio: 'ignore' });
    const local = execSync('git rev-parse HEAD', { cwd: REPO_DIR }).toString().trim();
    const remote = execSync('git rev-parse origin/main', { cwd: REPO_DIR }).toString().trim();
    if (local !== remote) {
      console.log('[self-update] pull...');
      execSync('git pull origin main', { cwd: REPO_DIR, stdio: 'ignore' });
      try { execSync('pkill -f server.py', { stdio: 'ignore' }); } catch {}
      setTimeout(() => {
        try {
          execSync('bash -c "cd ' + REPO_DIR + ' && source venv/bin/activate && setsid nohup python3 server.py > engine.log 2>&1 < /dev/null &"');
        } catch {}
        process.exit(0);
      }, 1500);
    }
  } catch (e) {}
}

setInterval(checkUpdate, 30000);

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
      [{ text: '📊 Status', callback_data: 'act:status' }, { text: '🎓 Latih', callback_data: 'act:train' }],
      [{ text: '💾 Simpan', callback_data: 'act:save' }],
    ],
  };
}

function detectIntent(text) {
  const t = text.toLowerCase();
  if (/^(ingat|catat|tolong ingat)[\s,:]/.test(t)) return 'TEACH';
  if (/(status|gimana kabar|udah belajar|statistik)/.test(t)) return 'STATUS';
  if (/(latih|belajar sekarang|training)/.test(t)) return 'TRAIN';
  if (/(simpan|save weights)/.test(t)) return 'SAVE';
  return 'CHAT';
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
    const intent = detectIntent(text);

    if (intent === 'TEACH') {
      const fact = text.replace(/^(ingat(\s+ya)?|catat|tolong ingat)[\s,:]+/i, '').trim() || text;
      await engine('/fact', { user_id: userId, fact });
      await engine('/train', { user: fact, ai: fact });
      const data = loadData();
      data.pairs.push({ user: fact, ai: fact, ts: Date.now() });
      if (!data.facts) data.facts = [];
      data.facts.push({ user_id: userId, fact, ts: Date.now() });
      saveData(data);
      await tg('sendMessage', { chat_id: chatId, text: `✅ Dicatat:\n"${fact}"` });
      return;
    }

    if (intent === 'STATUS') {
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
          `Pending train: ${s.pending}`,
        ].join('\n'),
      });
      return;
    }

    if (intent === 'TRAIN') {
      const r = await engine('/ingest');
      await tg('sendMessage', { chat_id: chatId, text: `⏳ ${r.queued} pairs masuk antrean. Chunks: ${r.chunks}` });
      return;
    }

    if (intent === 'SAVE') {
      await engine('/save');
      await tg('sendMessage', { chat_id: chatId, text: '💾 Weights disimpan.' });
      return;
    }

    const r = await engine('/chat', { user_id: userId, message: text });
    const reply = (r.reply || '').trim() || '(belum ada jawaban)';
    await tg('sendMessage', { chat_id: chatId, text: reply, reply_markup: keyboard() });
    await engine('/train', { user: text, ai: reply }).catch(() => {});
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
  const action = cb.data.split(':')[1];
  await tg('answerCallbackQuery', { callback_query_id: cb.id }).catch(() => {});

  try {
    if (action === 'status') {
      const s = await engineGet('/status');
      await tg('sendMessage', {
        chat_id: chatId,
        text: `📊 step ${s.step} | params ${s.params.toLocaleString()} | facts ${s.facts} | chunks ${s.chunks} | pending ${s.pending}`,
      });
    } else if (action === 'train') {
      const r = await engine('/ingest');
      await tg('sendMessage', { chat_id: chatId, text: `⏳ ${r.queued} pairs masuk antrean.` });
    } else if (action === 'save') {
      await engine('/save');
      await tg('sendMessage', { chat_id: chatId, text: '💾 Disimpan.' });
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

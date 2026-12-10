use axum::{
    extract::{Path, Query, Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::{delete, get, post},
    Json, Router,
};
use llama_cpp_2::{
    llama_backend::LlamaBackend,
    llama_batch::LlamaBatch,
    model::{AddBos, LlamaModel, Special},  // AddBos, Special are at model level
    model::params::LlamaModelParams,       // adjust import path
    context::params::LlamaContextParams,
    sampling::LlamaSampler,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    num::NonZeroU32,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

// ==================== Models (unchanged) ====================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Character {
    pub id: String,
    pub name: String,
    pub short_description: String,
    pub full_description: String,
    pub greeting: String,
    #[serde(default)]
    pub avatar: Option<String>,
    pub gender: String,
    pub subject: String,
    pub object: String,
    pub possessive: String,
    pub system_prompt: String,
    pub temperature: f32,
    pub max_tokens: i32,
}

#[derive(Debug, Deserialize)]
pub struct CharacterCreate {
    pub name: String,
    pub short_description: String,
    pub full_description: String,
    pub greeting: String,
    #[serde(default)]
    pub avatar: Option<String>,
    #[serde(default = "def_temp")]
    pub temperature: f32,
    #[serde(default = "def_tokens")]
    pub max_tokens: i32,
}
fn def_temp() -> f32 { 0.9 }
fn def_tokens() -> i32 { 100 }

#[derive(Debug, Deserialize)]
pub struct CharacterUpdate {
    pub id: String,
    #[serde(default)] pub name: Option<String>,
    #[serde(default)] pub short_description: Option<String>,
    #[serde(default)] pub full_description: Option<String>,
    #[serde(default)] pub greeting: Option<String>,
    #[serde(default)] pub avatar: Option<String>,
    #[serde(default)] pub temperature: Option<f32>,
    #[serde(default)] pub max_tokens: Option<i32>,
}

#[derive(Debug, Deserialize)]
pub struct MessageReq {
    pub message: String,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct Message {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Deserialize)]
pub struct LoadModelReq {
    #[serde(default)] pub model_path: Option<String>,
    #[serde(default = "def_ctx")] pub n_ctx: u32,
}
fn def_ctx() -> u32 { 8192 }

#[derive(Debug, Deserialize)]
pub struct IdQuery {
    pub char_id: String,
}

// ==================== Utilities (unchanged) ====================

fn rand_seed() -> u32 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(1234)
}

fn gen_id() -> String {
    format!(
        "{:08x}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u32
    )
}

// ==================== Character Manager (unchanged) ====================

pub struct CharacterManager {
    pub dir: PathBuf,
    pub hist_dir: PathBuf,
    pub char: Option<Character>,
    pub hist: Vec<Message>,
    pub current_id: Option<String>,
}

impl CharacterManager {
    pub fn new() -> Self {
        let dir = PathBuf::from("characters");
        let hist_dir = PathBuf::from("histories");
        fs::create_dir_all(&dir).ok();
        fs::create_dir_all(&hist_dir).ok();
        Self { dir, hist_dir, char: None, hist: vec![], current_id: None }
    }

    fn get_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{}.json", id))
    }
    fn get_hist_path(&self, id: &str) -> PathBuf {
        self.hist_dir.join(format!("{}.json", id))
    }

    pub fn create(&mut self, c: CharacterCreate) -> Result<Character, String> {
        let (g, s, o, p) = Self::detect_gender(&c.short_description);
        let sp = Self::build_prompt(&c.name, &g, &s, &o, &c.short_description, &c.full_description);
        let id = gen_id();

        let ch = Character {
            id: id.clone(),
            name: c.name,
            short_description: c.short_description,
            full_description: c.full_description.chars().take(2500).collect(),
            greeting: c.greeting.clone(),
            avatar: c.avatar,
            gender: g,
            subject: s,
            object: o,
            possessive: p,
            system_prompt: sp,
            temperature: c.temperature,
            max_tokens: c.max_tokens,
        };

        fs::write(self.get_path(&id), serde_json::to_string_pretty(&ch).unwrap())
            .map_err(|e| e.to_string())?;

        let hist = vec![Message { role: "assistant".into(), content: c.greeting }];
        fs::write(
            self.get_hist_path(&id),
            serde_json::to_string_pretty(&hist).unwrap(),
        )
            .map_err(|e| e.to_string())?;

        Ok(ch)
    }

    pub fn load(&mut self, id: &str) -> Result<Character, String> {
        if !valid_id(id) {
            return Err("Invalid character ID".into());
        }
        let path = self.get_path(id);
        if !path.exists() {
            return Err(format!("Character with ID '{}' not found", id));
        }
        let ch: Character = serde_json::from_str(
            &fs::read_to_string(&path).map_err(|e| e.to_string())?,
        )
            .map_err(|e| e.to_string())?;

        self.current_id = Some(ch.id.clone());
        self.char = Some(ch.clone());

        if !self.load_hist() {
            self.hist = vec![Message {
                role: "assistant".into(),
                content: ch.greeting.clone(),
            }];
            self.save_hist()?;
        }
        Ok(ch)
    }

    pub fn update(&mut self, data: CharacterUpdate) -> Result<Character, String> {
        if !valid_id(&data.id) {
            return Err("Invalid character ID".into());
        }
        let path = self.get_path(&data.id);
        if !path.exists() {
            return Err(format!("Character with ID '{}' not found", data.id));
        }
        let mut ch: Character = serde_json::from_str(
            &fs::read_to_string(&path).map_err(|e| e.to_string())?,
        )
            .map_err(|e| e.to_string())?;

        if let Some(v) = data.name { ch.name = v; }
        if let Some(v) = data.short_description { ch.short_description = v; }
        if let Some(v) = data.full_description {
            ch.full_description = v.chars().take(2500).collect();
        }
        if let Some(v) = data.greeting { ch.greeting = v; }
        if let Some(v) = data.avatar { ch.avatar = Some(v); }
        if let Some(v) = data.temperature { ch.temperature = v; }
        if let Some(v) = data.max_tokens { ch.max_tokens = v; }

        let (g, s, o, p) = Self::detect_gender(&ch.short_description);
        ch.gender = g;
        ch.subject = s;
        ch.object = o;
        ch.possessive = p;
        ch.system_prompt = Self::build_prompt(
            &ch.name,
            &ch.gender,
            &ch.subject,
            &ch.object,
            &ch.short_description,
            &ch.full_description,
        );

        fs::write(&path, serde_json::to_string_pretty(&ch).unwrap())
            .map_err(|e| e.to_string())?;

        let updated_id = ch.id.clone();
        let result = ch.clone();
        if self.current_id.as_deref() == Some(updated_id.as_str()) {
            self.char = Some(ch);
        }
        Ok(result)
    }

    pub fn list(&self) -> Vec<Value> {
        let mut chars = vec![];
        if let Ok(entries) = fs::read_dir(&self.dir) {
            for entry in entries.flatten() {
                if entry.path().extension().map_or(false, |e| e == "json") {
                    if let Ok(data) = fs::read_to_string(entry.path()) {
                        if let Ok(c) = serde_json::from_str::<Value>(&data) {
                            chars.push(json!({
                                "id": c["id"],
                                "name": c["name"],
                                "short_description": c["short_description"],
                                "gender": c["gender"],
                                "avatar": c["avatar"]
                            }));
                        }
                    }
                }
            }
        }
        chars
    }

    pub fn reset(&mut self) {
        if let Some(ch) = self.char.clone() {
            self.hist = vec![Message {
                role: "assistant".into(),
                content: ch.greeting,
            }];
            self.save_hist().ok();
        }
    }

    pub fn save_hist(&self) -> Result<(), String> {
        if let Some(id) = &self.current_id {
            fs::write(
                self.get_hist_path(id),
                serde_json::to_string_pretty(&self.hist).unwrap(),
            )
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub fn load_hist(&mut self) -> bool {
        if let Some(id) = &self.current_id {
            let p = self.get_hist_path(id);
            if p.exists() {
                if let Ok(data) = fs::read_to_string(&p) {
                    if let Ok(h) = serde_json::from_str::<Vec<Message>>(&data) {
                        self.hist = h;
                        return true;
                    }
                }
            }
        }
        false
    }

    pub fn del_from(&mut self, i: usize) -> bool {
        if i < self.hist.len() {
            self.hist.truncate(i);
            self.save_hist().ok();
            return true;
        }
        false
    }

    pub fn delete_character(&mut self, id: &str) -> Result<(), String> {
        if !valid_id(id) {
            return Err("Invalid character ID".into());
        }
        let p = self.get_path(id);
        if !p.exists() {
            return Err(format!("Character with ID '{}' not found", id));
        }
        fs::remove_file(p).map_err(|e| e.to_string())?;

        let hp = self.get_hist_path(id);
        if hp.exists() {
            fs::remove_file(hp).ok();
        }

        if self.current_id.as_deref() == Some(id) {
            self.char = None;
            self.current_id = None;
            self.hist.clear();
        }
        Ok(())
    }

    fn detect_gender(s: &str) -> (String, String, String, String) {
        let sl = s.to_lowercase();
        let male = ["male", "man", "boy", "guy", "he", "him", "his"];
        let female = ["female", "woman", "girl", "she", "her"];

        if male.iter().any(|&w| sl.contains(w)) {
            ("male".into(), "he".into(), "him".into(), "his".into())
        } else if female.iter().any(|&w| sl.contains(w)) {
            ("female".into(), "she".into(), "her".into(), "her".into())
        } else {
            ("unknown".into(), "they".into(), "them".into(), "their".into())
        }
    }

    fn build_prompt(
        name: &str,
        g: &str,
        s: &str,
        o: &str,
        short: &str,
        full: &str,
    ) -> String {
        let f: String = full.chars().take(2500).collect();
        format!(
            "You are {}. GENDER: {}. Use {}/{} for yourself.\n\
             DESCRIPTION: {}\n\
             FULL CHARACTER: {}\n\
             RULES: *actions*, plain speech, NEVER write for {{user}}, NEVER break character.",
            name, g, s, o, short, f
        )
    }
}

// ==================== Server State (unchanged) ====================

pub struct AppState {
    pub cm: CharacterManager,
    pub backend: Option<Arc<LlamaBackend>>,
    pub model: Option<Arc<LlamaModel>>,
    pub n_ctx: u32,
    pub auth_token: String,
    pub lan_mode: bool,
}

type SharedState = Arc<Mutex<AppState>>;

fn err(status: StatusCode, msg: String) -> Response {
    (status, Json(json!({ "detail": msg }))).into_response()
}

// ==================== Auth ====================

/// Токен лежит в auth.token рядом с бинарём; создаётся при первом запуске.
fn load_or_create_token() -> String {
    use rand::Rng;
    let p = std::path::Path::new("auth.token");
    if let Ok(t) = fs::read_to_string(p) {
        let t = t.trim().to_string();
        if t.len() >= 32 {
            return t;
        }
    }
    let mut rng = rand::thread_rng();
    let token: String = (0..32).map(|_| format!("{:02x}", rng.gen::<u8>())).collect();
    if let Err(e) = fs::write(p, &token) {
        eprintln!("⚠️ Cannot save auth.token: {}", e);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(p, fs::Permissions::from_mode(0o600)).ok();
    }
    token
}

/// LAN-IP машины: "подключение" наружу без реальной отправки пакетов.
fn lan_ip() -> Option<String> {
    let s = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    s.connect("8.8.8.8:80").ok()?;
    Some(s.local_addr().ok()?.ip().to_string())
}

/// Защита от path traversal через char_id (он подставляется в путь файла).
fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.chars().all(|c| c.is_ascii_alphanumeric())
}

async fn auth_mw(
    State(st): State<SharedState>,
    req: Request,
    next: Next,
) -> Response {
    let expected = { st.lock().unwrap().auth_token.clone() };
    let ok = req
        .headers()
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(|v| v == format!("Bearer {}", expected))
        .unwrap_or(false);
    if ok {
        next.run(req).await
    } else {
        err(StatusCode::UNAUTHORIZED, "Unauthorized: token required".into())
    }
}

// ==================== Handlers (core fixes) ====================

async fn qr_code(State(st): State<SharedState>) -> Response {
    let (token, lan) = {
        let s = st.lock().unwrap();
        (s.auth_token.clone(), s.lan_mode)
    };
    if !lan {
        return err(
            StatusCode::BAD_REQUEST,
            "Сервер доступен только с этого компьютера. Перезапустите с ZERTSALO_HOST=0.0.0.0".into(),
        );
    }
    let Some(ip) = lan_ip() else {
        return err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Не удалось определить IP в локальной сети".into(),
        );
    };
    let url = format!("http://{}:8080/?token={}", ip, token);
    let code = match qrcode::QrCode::new(url.as_bytes()) {
        Ok(c) => c,
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, format!("QR: {}", e)),
    };
    let svg = code
        .render::<qrcode::render::svg::Color>()
        .min_dimensions(320, 320)
        .dark_color(qrcode::render::svg::Color("#101a30"))
        .light_color(qrcode::render::svg::Color("#ffffff"))
        .build();
    Json(json!({ "svg": svg, "url": url })).into_response()
}

async fn model_status(State(st): State<SharedState>) -> impl IntoResponse {
    let s = st.lock().unwrap();
    Json(json!({ "loaded": s.model.is_some() }))
}

async fn load_model(
    State(st): State<SharedState>,
    Json(r): Json<LoadModelReq>,
) -> Response {
    let path = match r.model_path {
        Some(p) => p,
        None => match find_model() {
            Some(p) => p,
            None => {
                return err(
                    StatusCode::BAD_REQUEST,
                    "GGUF model not found in models/".into(),
                )
            }
        },
    };

    println!("🔄 Loading: {}", path);

    let backend = match LlamaBackend::init() {
        Ok(b) => b,
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, format!("Backend: {}", e)),
    };

    // Key fix: use LlamaModelParams directly instead of the params submodule import
    let model_params = LlamaModelParams::default().with_n_gpu_layers(1000);
    // No Box::pin needed; load_from_file accepts &LlamaModelParams
    let model = match LlamaModel::load_from_file(&backend, &path, &model_params) {
        Ok(m) => Arc::new(m),
        Err(e) => {
            return err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Load model: {}", e),
            )
        }
    };

    let mut s = st.lock().unwrap();
    s.backend = Some(Arc::new(backend));
    s.model = Some(model);
    s.n_ctx = r.n_ctx;
    println!("✅ Model loaded (n_ctx={})", r.n_ctx);
    Json(json!({ "status": "ok" })).into_response()
}

async fn unload_model(State(st): State<SharedState>) -> impl IntoResponse {
    let mut s = st.lock().unwrap();
    s.model = None;
    s.backend = None;
    println!("⚠️ Model unloaded");
    Json(json!({ "status": "ok" }))
}

async fn create_char(
    State(st): State<SharedState>,
    Json(c): Json<CharacterCreate>,
) -> Response {
    let mut s = st.lock().unwrap();
    match s.cm.create(c) {
        Ok(d) => {
            s.cm.char = Some(d.clone());
            s.cm.current_id = Some(d.id.clone());
            Json(json!({ "status": "ok", "character": d })).into_response()
        }
        Err(e) => err(StatusCode::BAD_REQUEST, e),
    }
}

async fn update_char(
    State(st): State<SharedState>,
    Json(data): Json<CharacterUpdate>,
) -> Response {
    let mut s = st.lock().unwrap();
    match s.cm.update(data) {
        Ok(d) => Json(json!({ "status": "ok", "character": d })).into_response(),
        Err(e) => err(StatusCode::NOT_FOUND, e),
    }
}

async fn load_char(
    State(st): State<SharedState>,
    Query(q): Query<IdQuery>,
) -> Response {
    if !valid_id(&q.char_id) {
        return err(StatusCode::BAD_REQUEST, "Invalid character ID".into());
    }
    let mut s = st.lock().unwrap();
    match s.cm.load(&q.char_id) {
        Ok(d) => Json(json!({ "status": "ok", "character": d })).into_response(),
        Err(e) => err(StatusCode::NOT_FOUND, e),
    }
}

async fn list_chars(State(st): State<SharedState>) -> impl IntoResponse {
    let s = st.lock().unwrap();
    Json(json!({ "characters": s.cm.list() }))
}

async fn delete_char(
    State(st): State<SharedState>,
    Query(q): Query<IdQuery>,
) -> Response {
    if !valid_id(&q.char_id) {
        return err(StatusCode::BAD_REQUEST, "Invalid character ID".into());
    }
    let mut s = st.lock().unwrap();
    match s.cm.delete_character(&q.char_id) {
        Ok(_) => Json(json!({ "status": "ok" })).into_response(),
        Err(e) => err(StatusCode::NOT_FOUND, e),
    }
}

async fn reset_char(State(st): State<SharedState>) -> impl IntoResponse {
    let mut s = st.lock().unwrap();
    s.cm.reset();
    let greet = s.cm.char.as_ref().map(|c| c.greeting.clone()).unwrap_or_default();
    Json(json!({ "status": "ok", "greeting": greet }))
}

async fn get_history(State(st): State<SharedState>) -> impl IntoResponse {
    let s = st.lock().unwrap();
    Json(json!({ "history": s.cm.hist }))
}

// ==================== Prompt Building (unchanged) ====================

fn build_prompt(
    system: &str,
    name: &str,
    hist: &[Message],
    last_msg: &str,
    max_chars: usize,
) -> String {
    let mut p = format!("System: {}\n\n", system);

    if hist.len() > 1 {
        let mut used = 0usize;
        let mut lines: Vec<String> = Vec::new();

        for m in hist.iter().rev().take(8).rev() {
            let role = if m.role == "user" { "User" } else { name };
            let line = format!("{}: {}\n", role, m.content);
            if used + line.len() > max_chars {
                break;
            }
            used += line.len();
            lines.push(line);
        }

        if !lines.is_empty() {
            p.push_str("⟨\n");
            for line in lines {
                p.push_str(&line);
            }
            p.push_str("⟨\n\n");
        }
    }

    p.push_str(&format!("User: {}\n{}:", last_msg, name));
    p
}

fn postprocess(mut s: String) -> String {
    // 1. ЖЕСТКАЯ ОЧИСТКА: Удаляем любые попытки модели написать за пользователя
    let bad_tails = [
        "\nUser:", " User:", "User:",
        "\nHuman:", " Human:", "Human:",
        "\n[User]", "\n<user>", "\nUser"
    ];

    for tail in bad_tails {
        if let Some(i) = s.find(tail) {
            // Обрезаем весь текст до этого места и убираем лишние пробелы/переносы строк в конце
            s = s[..i].trim_end().to_string();
        }
    }

    // 2. Очистка от системных фраз (ваша старая логика)
    for sw in ["How do you respond", "Please respond", "Write your", "What happens"] {
        if let Some(i) = s.find(sw) {
            s = s[..i].trim_end().to_string();
        }
    }

    // 3. Ограничение длины (ваша старая логика, немного улучшенная)
    if s.len() > 900 {
        let cut = &s[..900];
        let last = [". ", "* ", "! ", "? "]
            .iter()
            .filter_map(|sep| cut.rfind(sep))
            .max();
        s = match last {
            Some(i) if i > 50 => cut[..=i].trim_end().to_string(),
            _ => format!("{}...", cut),
        };
    }

    s
}

// ==================== Main Chat Handler (fixed token decoding) ====================

async fn chat(
    State(st): State<SharedState>,
    Json(r): Json<MessageReq>,
) -> Response {
    // 1) Достаём всё нужное под мьютексом
    let (system_prompt, char_name, temperature, max_tokens, hist_snapshot, model, backend, n_ctx) = {
        let s = st.lock().unwrap();
        let Some(model) = s.model.clone() else {
            return err(StatusCode::BAD_REQUEST, "Модель не загружена".into());
        };
        let Some(ch) = s.cm.char.as_ref() else {
            return err(StatusCode::BAD_REQUEST, "Персонаж не выбран".into());
        };
        // Бэкенд не клонируется, поэтому мы просто берём ссылку на него.
        // Так как мы залочили Mutex, мы не можем передать ссылку в spawn_blocking.
        // Решение: мы не будем инициализировать бэкенд внутри spawn_blocking,
        // а сделаем это один раз и будем использовать.
        // Поскольку LlamaBackend не Clone, проще всего инициализировать его
        // при загрузке модели и хранить в AppState. А в chat() мы просто
        // создадим контекст внутри spawn_blocking, используя новый LlamaBackend?
        // НЕТ, это вызовет ту же ошибку.

        // В llama-cpp-2 LlamaBackend можно получить из LlamaModel? Нет.
        // Придётся хранить Arc<LlamaBackend>.

        // Внесём изменение в AppState: backend: Option<Arc<LlamaBackend>>

        let backend = s.backend.clone();
        (
            ch.system_prompt.clone(),
            ch.name.clone(),
            ch.temperature,
            ch.max_tokens,
            s.cm.hist.clone(),
            model,
            backend,
            s.n_ctx,
        )
    };

    let max_prompt_chars = (n_ctx as usize * 3)
        .saturating_sub(max_tokens as usize * 3)
        .saturating_sub(1500);

    let prompt = build_prompt(
        &system_prompt,
        &char_name,
        &hist_snapshot,
        &r.message,
        max_prompt_chars,
    );

    let result = tokio::task::spawn_blocking(move || -> Result<String, String> {
        // Используем бэкенд, который передали из AppState, а не создаём новый!
        let backend = backend.ok_or("Бэкенд не инициализирован")?;

        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(n_ctx));

        // Передаём ссылку на бэкенд: &*backend
        let mut ctx = model
            .new_context(&*backend, ctx_params)
            .map_err(|e| format!("Context: {}", e))?;

        let tokens = model
            .str_to_token(&prompt, AddBos::Always)
            .map_err(|e| format!("Tokenize: {}", e))?;

        // ... ОСТАЛЬНОЙ КОД ГЕНЕРАЦИИ БЕЗ ИЗМЕНЕНИЙ ...

        let mut batch = LlamaBatch::new(tokens.len().max(1), 1);
        for (i, &tok) in tokens.iter().enumerate() {
            let is_last = i == tokens.len() - 1;
            batch
                .add(tok, i as i32, &[0], is_last)  // add requires 4 parameters: token, pos, seq_ids, logits
                .map_err(|e| format!("Batch add: {}", e))?;
        }
        ctx.decode(&mut batch)
            .map_err(|e| format!("Decode prompt: {}", e))?;

        let mut sampler = LlamaSampler::chain_simple([
            LlamaSampler::penalties(64, 1.15, 0.0, 0.0),
            LlamaSampler::top_p(0.9, 1),
            LlamaSampler::top_k(40),
            LlamaSampler::temp(temperature),
            LlamaSampler::dist(rand_seed()),
        ]);

        let stops = [
            "\nUser:",
            "\n\n\n",
            "How do you",
            "Please respond",
            "Write your",
            "---",
            "⟨",
            "⟩",
            " User:",
            "User:",
        ];

        let mut output = String::new();
        let mut n_cur = tokens.len() as i32;
        let max_gen = max_tokens as i32;

        for _ in 0..max_gen {
            let token = sampler.sample(&ctx, batch.n_tokens() - 1);
            sampler.accept(token);

            if model.is_eog_token(token) {
                break;
            }

            // token_to_str is a method of LlamaModel
            if let Ok(piece) = model.token_to_str(token, Special::Tokenize) {
                output.push_str(&piece);

                if stops.iter().any(|s| output.contains(s)) {
                    break;
                }
            }

            batch.clear();
            batch
                .add(token, n_cur, &[0], true)
                .map_err(|e| format!("Batch add gen: {}", e))?;
            ctx.decode(&mut batch)
                .map_err(|e| format!("Decode gen: {}", e))?;
            n_cur += 1;
        }

        Ok(output)
    })
        .await;

    let response_text = match result {
        Ok(Ok(text)) => postprocess(text),
        Ok(Err(e)) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => {
            return err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Join: {}", e),
            )
        }
    };

    {
        let mut s = st.lock().unwrap();
        s.cm.hist.push(Message {
            role: "user".into(),
            content: r.message,
        });
        s.cm.hist.push(Message {
            role: "assistant".into(),
            content: response_text.clone(),
        });
        s.cm.save_hist().ok();
    }

    Json(json!({ "response": response_text, "character": char_name })).into_response()
}

async fn del_msg(State(st): State<SharedState>, Path(i): Path<usize>) -> Response {
    let mut s = st.lock().unwrap();
    if s.cm.char.is_none() {
        return err(StatusCode::BAD_REQUEST, "No character selected".into());
    }
    if s.cm.del_from(i) {
        Json(json!({ "status": "ok" })).into_response()
    } else {
        err(StatusCode::BAD_REQUEST, "Index error".into())
    }
}

// ==================== main (unchanged) ====================

async fn index_page() -> Response {
    match fs::read_to_string("frontend/index.html") {
        Ok(html) => Html(html).into_response(),
        Err(_) => (StatusCode::NOT_FOUND, "frontend/index.html not found").into_response(),
    }
}

#[tokio::main]
async fn main() {
    match find_model() {
        Some(p) => println!("🔍 Model found: {}", p),
        None => println!("⚠️ GGUF model not found in models/"),
    }

    let host = std::env::var("ZERTSALO_HOST").unwrap_or_else(|_| "127.0.0.1".into());
    let lan_mode = host != "127.0.0.1";

    let state: SharedState = Arc::new(Mutex::new(AppState {
        cm: CharacterManager::new(),
        backend: None,
        model: None,
        n_ctx: 8192,
        auth_token: load_or_create_token(),
        lan_mode,
    }));

    // Все /api/* — только по Bearer-токену
    let api = Router::new()
        .route("/api/qr", get(qr_code))
        .route("/api/model/status", get(model_status))
        .route("/api/model/load", post(load_model))
        .route("/api/model/unload", post(unload_model))
        .route("/api/character/list", get(list_chars))
        .route("/api/character/create", post(create_char))
        .route("/api/character/update", post(update_char))
        .route("/api/character/load", post(load_char))
        .route("/api/character/delete", post(delete_char))
        .route("/api/character/reset", post(reset_char))
        .route("/api/chat/history", get(get_history))
        .route("/api/chat", post(chat))
        .route("/api/chat/message/:i", delete(del_msg))
        .route_layer(middleware::from_fn_with_state(state.clone(), auth_mw));

    let app = Router::new()
        .route("/", get(index_page))
        .merge(api)
        .with_state(state.clone());

    // По умолчанию — только эта машина. Для доступа из локальной сети (телефон):
    //   ZERTSALO_HOST=0.0.0.0 ./zertsalo
    let addr = format!("{}:8080", host);

    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .unwrap_or_else(|e| panic!("Failed to bind {}: {}", addr, e));

    let shown = if host == "127.0.0.1" { "localhost".to_string() } else { host.clone() };
    println!("🚀 Zertsalo: http://{}:8080", shown);
    {
        let t = state.lock().unwrap().auth_token.clone();
        println!("🔑 Ссылка для входа: http://{}:8080/?token={}", shown, t);
        if host == "0.0.0.0" {
            println!("   (на телефоне замените 0.0.0.0 на IP этого компьютера в локальной сети)");
        }
    }
    println!("   Ctrl+C — graceful shutdown.");

    let shutdown = async {
        tokio::signal::ctrl_c()
            .await
            .expect("Ctrl+C handler");
        println!("\n⏹️  Shutting down server...");
    };

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await
        .unwrap();

    {
        let mut s = state.lock().unwrap();
        s.cm.save_hist().ok();
        s.model = None;
        s.backend = None;
    }
    println!("✅ Server stopped gracefully");
}

fn find_model() -> Option<String> {
    let models = std::path::Path::new("models");
    if !models.exists() {
        return None;
    }
    let mut stack = vec![models.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = match fs::read_dir(&dir) {
            Ok(e) => e,
            Err(_) => continue,
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().map_or(false, |e| e == "gguf") {
                return Some(p.to_string_lossy().to_string());
            }
        }
    }
    None
}
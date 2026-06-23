//! DeepSeek tool calling live smoke tests.
//!
//! These tests call the real DeepSeek API and are intentionally ignored by default.

use std::{collections::HashMap, error::Error, fs, path::PathBuf, time::Duration};

use tokio::time::timeout;
use tycoder_ai::create_provider;
use tycoder_core::{
    llm::{LlmClientConfig, LlmContent, LlmEvent, LlmMessage, LlmProvider, LlmRole},
    tool::{ExecutionMode, ToolDefinition, ToolOrigin},
};

#[derive(Debug)]
struct CapturedToolCall {
    call_id: String,
    name: String,
    arguments: serde_json::Value,
}

#[tokio::test]
#[ignore = "requires DeepSeek credentials and TYCODER_LIVE_DEEPSEEK=1"]
async fn deepseek_openai_tool_call_round_trip() -> Result<(), Box<dyn Error>> {
    run_deepseek_tool_round_trip(".env_openai", "openai").await
}

#[tokio::test]
#[ignore = "requires DeepSeek credentials and TYCODER_LIVE_DEEPSEEK=1"]
async fn deepseek_anthropic_tool_call_round_trip() -> Result<(), Box<dyn Error>> {
    run_deepseek_tool_round_trip(".env", "anthropic").await
}

async fn run_deepseek_tool_round_trip(
    env_file: &str,
    expected_provider: &str,
) -> Result<(), Box<dyn Error>> {
    if std::env::var("TYCODER_LIVE_DEEPSEEK").as_deref() != Ok("1") {
        eprintln!("skipping live DeepSeek test; set TYCODER_LIVE_DEEPSEEK=1 to run");
        return Ok(());
    }

    let (provider_kind, config) = config_from_env_file(env_file)?;
    assert_eq!(provider_kind, expected_provider);

    let provider = create_provider(&provider_kind, config);
    let tools = vec![weather_tool()];
    let messages = vec![
        LlmMessage::system(
            "You are a tool-calling test assistant. When asked about weather, call get_weather exactly once before answering.",
        ),
        LlmMessage::user("What is the weather in Hangzhou? Use the get_weather tool."),
    ];

    let tool_call = collect_tool_call(&*provider, messages, tools.clone()).await?;
    assert_eq!(tool_call.name, "get_weather");
    let location = tool_call
        .arguments
        .get("location")
        .and_then(|value| value.as_str())
        .unwrap_or_default();
    assert!(
        location.to_ascii_lowercase().contains("hangzhou") || location.contains("杭州"),
        "expected Hangzhou location, got arguments: {:?}",
        tool_call.arguments
    );

    let messages = vec![
        LlmMessage::system(
            "You are a tool-calling test assistant. Answer only from tool results after a tool call completes.",
        ),
        LlmMessage::user("What is the weather in Hangzhou? Use the get_weather tool."),
        LlmMessage {
            role: LlmRole::Assistant,
            content: vec![LlmContent::ToolCall {
                call_id: tool_call.call_id.clone(),
                name: tool_call.name.clone(),
                arguments: tool_call.arguments.clone(),
            }],
            name: None,
            reasoning_content: None,
        },
        LlmMessage::tool(
            tool_call.name,
            tool_call.call_id,
            r#"{"location":"Hangzhou","condition":"sunny","temperature_c":26}"#,
            false,
        ),
    ];

    let answer = collect_text(&*provider, messages).await?;
    assert!(
        answer.contains("26") && answer.to_ascii_lowercase().contains("sunny"),
        "expected answer to include tool result, got: {answer}",
    );

    Ok(())
}

async fn collect_tool_call(
    provider: &dyn LlmProvider,
    messages: Vec<LlmMessage>,
    tools: Vec<ToolDefinition>,
) -> Result<CapturedToolCall, Box<dyn Error>> {
    let mut rx = provider.generate(messages, tools).await?;
    let mut call_id = String::new();
    let mut name = String::new();
    let mut arguments = String::new();

    while let Some(event) = next_event(&mut rx).await? {
        match event {
            LlmEvent::ToolCallStart {
                call_id: id,
                name: tool_name,
                arguments: initial_arguments,
            } => {
                call_id = id;
                name = tool_name;
                arguments.push_str(&initial_arguments);
            }
            LlmEvent::ToolCallDelta { delta, .. } => arguments.push_str(&delta),
            LlmEvent::ToolCallEnd {
                call_id: id,
                name: tool_name,
                arguments: final_arguments,
            } => {
                call_id = id;
                name = tool_name;
                if !final_arguments.is_empty() {
                    arguments = final_arguments;
                }
                break;
            }
            LlmEvent::Done { .. } => break,
            LlmEvent::Error { message } => return Err(test_error(message)),
            _ => {}
        }
    }

    if call_id.is_empty() || name.is_empty() || arguments.is_empty() {
        return Err(test_error(format!(
            "expected tool call, got call_id={call_id:?}, name={name:?}, arguments={arguments:?}"
        )));
    }

    Ok(CapturedToolCall {
        call_id,
        name,
        arguments: serde_json::from_str(&arguments)?,
    })
}

async fn collect_text(
    provider: &dyn LlmProvider,
    messages: Vec<LlmMessage>,
) -> Result<String, Box<dyn Error>> {
    let mut rx = provider.generate(messages, Vec::new()).await?;
    let mut text = String::new();

    while let Some(event) = next_event(&mut rx).await? {
        match event {
            LlmEvent::ContentDelta { delta } => text.push_str(&delta),
            LlmEvent::Done { .. } => break,
            LlmEvent::Error { message } => return Err(test_error(message)),
            _ => {}
        }
    }

    Ok(text)
}

async fn next_event(
    rx: &mut tokio::sync::mpsc::UnboundedReceiver<LlmEvent>,
) -> Result<Option<LlmEvent>, Box<dyn Error>> {
    timeout(Duration::from_secs(90), rx.recv())
        .await
        .map_err(|_| test_error("timed out waiting for LLM event"))
}

fn config_from_env_file(env_file: &str) -> Result<(String, LlmClientConfig), Box<dyn Error>> {
    let vars = read_env_file(env_file)?;
    let provider_kind = vars
        .get("TYCODER_PROVIDER")
        .cloned()
        .unwrap_or_else(|| "openai".to_string());
    let base_url = vars
        .get("TYCODER_BASE_URL")
        .cloned()
        .unwrap_or_else(|| default_base_url(&provider_kind).to_string());
    let api_key = vars
        .get("TYCODER_API_KEY")
        .cloned()
        .ok_or_else(|| test_error(format!("TYCODER_API_KEY missing in {env_file}")))?;
    let model_id = vars
        .get("TYCODER_MODEL")
        .cloned()
        .unwrap_or_else(|| "deepseek-v4-flash".to_string());

    Ok((
        provider_kind,
        LlmClientConfig {
            base_url,
            api_key,
            model_id,
            extras: serde_json::Value::Null,
            ..LlmClientConfig::default()
        },
    ))
}

fn read_env_file(env_file: &str) -> Result<HashMap<String, String>, Box<dyn Error>> {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.pop();
    path.pop();
    path.push(env_file);

    let contents = fs::read_to_string(&path)?;
    let mut vars = HashMap::new();
    for line in contents.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        vars.insert(
            key.trim().to_string(),
            value.trim().trim_matches('"').to_string(),
        );
    }
    Ok(vars)
}

fn default_base_url(provider_kind: &str) -> &'static str {
    match provider_kind {
        "anthropic" => "https://api.anthropic.com",
        "gemini" => "https://generativelanguage.googleapis.com",
        _ => "https://api.openai.com/v1",
    }
}

fn weather_tool() -> ToolDefinition {
    ToolDefinition {
        name: "get_weather".to_string(),
        description: "Get the current weather for one city.".to_string(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "City name, for example Hangzhou"
                }
            },
            "required": ["location"]
        }),
        origin: ToolOrigin::Builtin,
        execution_mode: ExecutionMode::Sequential,
    }
}

fn test_error(message: impl Into<String>) -> Box<dyn Error> {
    std::io::Error::other(message.into()).into()
}

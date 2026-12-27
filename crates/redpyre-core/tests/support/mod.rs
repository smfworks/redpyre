use axum::{
    body::{to_bytes, Body},
    http::Request,
};
use redpyre_core::server::{app, ServeConfig};
use serde_json::Value;
use tower::ServiceExt;

#[derive(Clone)]
pub struct Client(axum::Router);

impl Client {
    pub fn new(cfg: ServeConfig) -> Self {
        Self(app(&cfg).unwrap())
    }

    pub async fn request(&self, request: Request<Body>) -> (u16, String) {
        let response = self.0.clone().oneshot(request).await.unwrap();
        let status = response.status().as_u16();
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, String::from_utf8(body.to_vec()).unwrap())
    }

    pub async fn post_raw(&self, path: &str, body: &str) -> (u16, String) {
        let request = Request::post(path)
            .header("Content-Type", "application/json")
            .header("Content-Length", body.len())
            .body(Body::from(body.to_owned()))
            .unwrap();
        self.request(request).await
    }

    pub async fn post_status(&self, path: &str, body: &Value) -> (u16, Value) {
        let (status, text) = self.post_raw(path, &body.to_string()).await;
        (status, serde_json::from_str(&text).unwrap())
    }

    pub async fn post_json(&self, path: &str, body: &Value) -> Value {
        let (status, value) = self.post_status(path, body).await;
        assert_eq!(status, 200, "{value}");
        value
    }

    pub async fn post_text(&self, path: &str, body: &Value) -> String {
        let (status, text) = self.post_raw(path, &body.to_string()).await;
        assert_eq!(status, 200, "{text}");
        text
    }
}

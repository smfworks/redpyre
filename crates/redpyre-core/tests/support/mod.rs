use axum::{
    body::{to_bytes, Body},
    http::{HeaderMap, Request},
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
        let (status, _, body) = self.request_with_headers(request).await;
        (status, body)
    }

    pub async fn request_with_headers(&self, request: Request<Body>) -> (u16, HeaderMap, String) {
        let response = self.0.clone().oneshot(request).await.unwrap();
        let (parts, body) = response.into_parts();
        let body = to_bytes(body, usize::MAX).await.unwrap();
        (
            parts.status.as_u16(),
            parts.headers,
            String::from_utf8(body.to_vec()).unwrap(),
        )
    }

    fn post_request(path: &str, body: String) -> Request<Body> {
        Request::post(path)
            .header("Content-Type", "application/json")
            .header("Content-Length", body.len())
            .body(Body::from(body))
            .unwrap()
    }

    pub async fn post_raw(&self, path: &str, body: &str) -> (u16, String) {
        self.request(Self::post_request(path, body.to_owned()))
            .await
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
        self.post_with_headers(path, body).await.1
    }

    pub async fn post_with_headers(&self, path: &str, body: &Value) -> (HeaderMap, String) {
        let (status, headers, text) = self
            .request_with_headers(Self::post_request(path, body.to_string()))
            .await;
        assert_eq!(status, 200, "{text}");
        (headers, text)
    }
}

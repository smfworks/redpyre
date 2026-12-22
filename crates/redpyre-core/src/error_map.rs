pub fn error_map(msg: impl Into<String>) -> redpyre_hal::HalError {
    redpyre_hal::HalError::Message(msg.into())
}

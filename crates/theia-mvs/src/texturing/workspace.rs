//! Fallible temporary storage for the texture baker.
use theia_core::{Result, TheiaError};

pub(super) fn reserve<T>(len: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| TheiaError::Numerical("texture workspace exceeds capacity"))?;
    Ok(data)
}

pub(super) fn filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>> {
    let mut data = reserve(len)?;
    data.resize(len, value);
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refuses_unrepresentable_storage_before_allocation() {
        let _guard = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_test_writer()
                .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
                .finish(),
        );
        let count = tracing::info_span!("arrange")
            .in_scope(|| (isize::MAX as usize) / size_of::<[f64; 7]>() + 1);
        let result = tracing::info_span!("act").in_scope(|| reserve::<[f64; 7]>(count));
        tracing::info_span!("assert")
            .in_scope(|| assert!(matches!(result, Err(TheiaError::Numerical(_)))));
    }
}

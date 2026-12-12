/** 25 MB document limit + 1 MB multipart framing overhead, aligned with backend middleware. */
export const MAX_BFF_UPLOAD_BYTES = 25 * 1024 * 1024 + 1_048_576;

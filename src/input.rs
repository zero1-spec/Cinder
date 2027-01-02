use std::ops::Deref;

/// Editable text with a cursor. The cursor is a byte offset that always sits on a
/// character boundary; derefs to `str` for reading.
#[derive(Debug, Clone, Default)]
pub struct TextInput {
    text: String,
    cursor: usize,
}

impl Deref for TextInput {
    type Target = str;

    fn deref(&self) -> &str {
        &self.text
    }
}

impl TextInput {
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// Replace the whole text and put the cursor at the end.
    pub fn set(&mut self, text: impl Into<String>) {
        self.text = text.into();
        self.cursor = self.text.len();
    }

    pub fn clear(&mut self) {
        self.set("");
    }

    /// Move the cursor to `offset`, rounding down to a character boundary.
    pub fn move_to(&mut self, offset: usize) {
        let mut offset = offset.min(self.text.len());
        while !self.text.is_char_boundary(offset) {
            offset -= 1;
        }
        self.cursor = offset;
    }

    pub fn insert(&mut self, text: &str) {
        self.text.insert_str(self.cursor, text);
        self.cursor += text.len();
    }

    /// Replace everything between `start` and the cursor.
    pub fn replace_before_cursor(&mut self, start: usize, text: &str) {
        self.text.replace_range(start..self.cursor, text);
        self.cursor = start + text.len();
    }

    pub fn left(&mut self) {
        self.cursor = self.prev_char();
    }

    pub fn right(&mut self) {
        self.cursor = self.next_char();
    }

    pub fn word_left(&mut self) {
        self.cursor = self.prev_word();
    }

    pub fn word_right(&mut self) {
        let rest = &self.text[self.cursor..];
        let word = rest.len() - rest.trim_start().len();
        self.cursor += rest[word..]
            .find(char::is_whitespace)
            .map_or(rest.len(), |len| word + len);
    }

    pub fn line_start(&mut self) {
        self.cursor = self.current_line_start();
    }

    pub fn line_end(&mut self) {
        let rest = &self.text[self.cursor..];
        self.cursor += rest.find('\n').unwrap_or(rest.len());
    }

    pub fn backspace(&mut self) {
        self.replace_before_cursor(self.prev_char(), "");
    }

    pub fn delete(&mut self) {
        let end = self.next_char();
        self.text.replace_range(self.cursor..end, "");
    }

    pub fn delete_word_left(&mut self) {
        self.replace_before_cursor(self.prev_word(), "");
    }

    pub fn delete_to_line_start(&mut self) {
        self.replace_before_cursor(self.current_line_start(), "");
    }

    fn prev_char(&self) -> usize {
        self.text[..self.cursor]
            .char_indices()
            .next_back()
            .map_or(0, |(idx, _)| idx)
    }

    fn next_char(&self) -> usize {
        self.cursor + self.text[self.cursor..].chars().next().map_or(0, char::len_utf8)
    }

    fn prev_word(&self) -> usize {
        self.text[..self.cursor]
            .trim_end()
            .char_indices()
            .rev()
            .find(|(_, c)| c.is_whitespace())
            .map_or(0, |(idx, c)| idx + c.len_utf8())
    }

    fn current_line_start(&self) -> usize {
        self.text[..self.cursor].rfind('\n').map_or(0, |idx| idx + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(text: &str, cursor: usize) -> TextInput {
        let mut input = TextInput::default();
        input.set(text);
        input.move_to(cursor);
        input
    }

    #[test]
    fn edits_at_the_cursor_with_multibyte_text() {
        let mut input = at("héllo 你好", usize::MAX);
        input.left();
        input.backspace();
        assert_eq!(&*input, "héllo 好");
        input.line_start();
        input.right();
        input.delete();
        input.insert("e");
        assert_eq!((&*input, input.cursor()), ("hello 好", 2));
        // Rounds down instead of splitting a character.
        input.move_to(7);
        assert_eq!(input.cursor(), 6);
    }

    #[test]
    fn edges_are_no_ops() {
        let mut input = TextInput::default();
        input.left();
        input.right();
        input.word_left();
        input.word_right();
        input.backspace();
        input.delete();
        input.delete_word_left();
        input.delete_to_line_start();
        assert_eq!((&*input, input.cursor()), ("", 0));
    }

    #[test]
    fn moves_and_deletes_by_word_and_line() {
        let mut input = at("one two\nthree  four", usize::MAX);
        input.word_left();
        assert_eq!(input.cursor(), 15);
        input.delete_word_left();
        assert_eq!(&*input, "one two\nfour");
        input.line_end();
        input.delete_to_line_start();
        assert_eq!(&*input, "one two\n");
        input.move_to(0);
        input.word_right();
        assert_eq!(input.cursor(), 3);
        input.word_right();
        assert_eq!(input.cursor(), 7);
        input.line_end();
        assert_eq!(input.cursor(), 7);
    }
}

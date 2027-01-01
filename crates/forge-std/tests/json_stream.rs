#![cfg(feature = "json")]

use forge_std::{json, Deserialize, Deserializer, Result};
use std::io::{self, BufReader, Cursor, Read};

fn fails_once<T>(mut values: impl Iterator<Item = Result<T>>) {
    assert!(matches!(values.next(), Some(Err(_))));
    assert!(values.next().is_none());
    assert!(values.next().is_none());
}

#[derive(Debug, Deserialize, PartialEq)]
struct Row {
    id: u32,
}

#[test]
fn texts_and_arrays_borrow_and_stop_before_bad_input() {
    let text = String::from(" \"Ada\"\n\"Lin\"  {broken");
    let mut names: json::JsonStream<'_, &str> = json::stream(&text);
    let first = names.by_ref().take(2).collect::<Result<Vec<_>>>().unwrap();
    assert_eq!(first, ["Ada", "Lin"]);
    assert_eq!(first[0].as_ptr(), text[2..].as_ptr());
    assert_eq!(names.byte_offset(), 12);
    fails_once(names);

    let input = b"{\"id\":1}\r\n{\"id\":2}{\"id\":3}";
    assert_eq!(
        json::stream_slice::<Row>(input)
            .collect::<Result<Vec<_>>>()
            .unwrap(),
        [Row { id: 1 }, Row { id: 2 }, Row { id: 3 }]
    );
    let raw = json::stream_slice::<json::RawValue>(input)
        .nth(2)
        .unwrap()
        .unwrap();
    assert_eq!(raw.as_bytes().as_ptr(), input[18..].as_ptr());

    let bytes = b" [ {\"nested\": [true, null]}, \"ok\", \"\xff\" ]";
    let mut values: json::JsonArrayStream<'_, json::RawValue> =
        json::stream_array_slice(bytes).unwrap();
    assert_eq!(values.byte_offset(), 2);
    let prefix = values.by_ref().take(2).collect::<Result<Vec<_>>>().unwrap();
    assert_eq!(prefix[0].as_str(), r#"{"nested": [true, null]}"#);
    assert_eq!(prefix[0].as_bytes().as_ptr(), bytes[3..].as_ptr());
    assert_eq!(prefix[1].as_str(), "\"ok\"");
    assert_eq!(bytes[values.byte_offset()], b',');
    fails_once(values);

    let mut invalid = json::stream_slice::<&str>(b"\"ok\" \"\xff\"");
    assert_eq!(invalid.next().unwrap().unwrap(), "ok");
    fails_once(invalid);
}

#[test]
fn scalars_and_errors_are_terminal() {
    assert_eq!(
        json::stream::<u8>(" 1 2\n3")
            .collect::<Result<Vec<_>>>()
            .unwrap(),
        [1, 2, 3]
    );
    assert!(json::stream::<u8>(" \r\n ").next().is_none());
    for bad in [
        "1-2",
        "01",
        "truefalse",
        "nullx",
        "{]",
        "\"\\uDE00\"",
        "[1,]",
    ] {
        fails_once(json::stream::<json::RawValue>(bad));
    }
    let mut typed = json::stream::<u8>("1 true 2");
    assert_eq!(typed.next().unwrap().unwrap(), 1);
    fails_once(typed);

    struct Stuck;
    impl<'de> Deserialize<'de> for Stuck {
        fn deserialize<D: Deserializer<'de>>(_: &mut D) -> Result<Self> {
            Ok(Self)
        }
    }
    fails_once(json::stream::<Stuck>("1"));
    fails_once(json::stream_array::<Stuck>("[1]").unwrap());
}

#[test]
fn array_delimiters_and_suffix_are_checked_on_demand() {
    for s in ["", "  null", "{", "1"] {
        assert!(json::stream_array::<u8>(s).is_err());
        assert!(json::stream_array_reader::<u8, _>(s.as_bytes()).is_err());
    }
    for s in ["[]", " \n[ \t ]\r\n"] {
        assert!(json::stream_array::<u8>(s).unwrap().next().is_none());
        assert!(json::stream_array_reader::<u8, _>(s.as_bytes())
            .unwrap()
            .next()
            .is_none());
    }
    for (s, valid) in [
        ("[", 0),
        ("[,1]", 0),
        ("[] extra", 0),
        ("[1,]", 1),
        ("[1, 2", 2),
        ("[1] trailing", 1),
        ("[1 2]", 1),
        ("[1,,2]", 1),
        ("[1, false, 3]", 1),
    ] {
        let mut memory = json::stream_array::<u8>(s).unwrap();
        let mut reader = json::stream_array_reader::<u8, _>(s.as_bytes()).unwrap();
        for n in 1..=valid {
            assert_eq!(memory.next(), Some(Ok(n)), "{s}");
            assert_eq!(reader.next(), Some(Ok(n)), "{s}");
        }
        fails_once(memory);
        fails_once(reader);
    }
    let mut values = json::stream_array::<u8>("[1, 2, broken]").unwrap();
    assert_eq!(
        values.by_ref().take(2).collect::<Result<Vec<_>>>().unwrap(),
        [1, 2]
    );
    fails_once(values);
}

#[derive(Debug, Deserialize, PartialEq)]
struct Message {
    text: String,
    items: Vec<Vec<u8>>,
}

fn chunks(input: &str, size: usize) -> BufReader<Cursor<&[u8]>> {
    BufReader::with_capacity(size, Cursor::new(input.as_bytes()))
}

#[test]
fn arbitrary_chunk_boundaries_preserve_unicode_and_escapes() {
    let row = r#"{
  "text": "é🚀\"}\\\n[\uD83C\uDF0D",
  "items": [[1, 2], []]
}"#;
    let message = json::from_str::<Message>(row).unwrap();
    assert_eq!(message.text, "é🚀\"}\\\n[🌍");
    let texts = format!("\n{row}{row}\r\n{row}");
    let array = format!(" \t[{row},\n{row}, {row}] ");
    for size in 1..=7 {
        let plain = json::stream_reader::<Message, _>(chunks(&texts, size));
        let array = json::stream_array_reader::<Message, _>(chunks(&array, size)).unwrap();
        for mut stream in [plain, array] {
            for _ in 0..3 {
                assert_eq!(stream.next().unwrap().unwrap(), message);
            }
            assert!(stream.next().is_none());
            assert!(stream.next().is_none());
        }
        let numbers = json::stream_reader::<f64, _>(chunks("1 -2.5e+2\n3", size));
        assert_eq!(
            numbers.collect::<Result<Vec<_>>>().unwrap(),
            [1., -250., 3.]
        );
        let flags = json::stream_reader::<Option<bool>, _>(chunks("true false null", size));
        assert_eq!(
            flags.collect::<Result<Vec<_>>>().unwrap(),
            [Some(true), Some(false), None]
        );
        let names = json::stream_reader::<String, _>(chunks(r#""👋\"" "a\\""#, size));
        assert_eq!(names.collect::<Result<Vec<_>>>().unwrap(), ["👋\"", "a\\"]);
    }
}

#[test]
fn reader_stops_at_the_exact_record_boundary() {
    let mut source = Cursor::new(b"{\"id\":1}{\"id\":2}invalid");
    let first = json::stream_reader::<Row, _>(&mut source)
        .take(2)
        .collect::<Result<Vec<_>>>()
        .unwrap();
    assert_eq!(first, [Row { id: 1 }, Row { id: 2 }]);
    assert_eq!(source.position(), 16);
    let mut source = Cursor::new(b"[1,2,invalid]");
    let mut rows = json::stream_array_reader::<u8, _>(&mut source).unwrap();
    assert_eq!(rows.next(), Some(Ok(1)));
    assert_eq!(source.position(), 2);
}

#[test]
fn reader_reports_absolute_locations_and_limits_nesting() {
    for bad in [
        "1-2",
        "01",
        "truefalse",
        "[}",
        "[1,",
        "[1,]",
        "\"broken",
        "1.",
    ] {
        fails_once(json::stream_reader::<u8, _>(chunks(bad, 1)));
    }
    fails_once(json::stream_reader::<String, _>(&b"\"\xff\""[..]));
    for input in ["{\"id\":1}   {\"id\":?}", "{\"id\":1}\r\n{\n \"id\":?}"] {
        let error = json::stream::<Row>(input).nth(1).unwrap().unwrap_err();
        let mut reader = json::stream_reader::<Row, _>(chunks(input, 3));
        assert_eq!(reader.nth(1).unwrap().unwrap_err(), error);
        assert!(reader.next().is_none());
    }
    let deep = "[".repeat(129);
    let mut texts = json::stream_reader::<u8, _>(chunks(&deep, 1));
    let mut array = json::stream_array_reader::<u8, _>(chunks(&deep, 7)).unwrap();
    for stream in [&mut texts, &mut array] {
        let error = stream.next().unwrap().unwrap_err();
        assert_eq!(error.message, "nesting limit exceeded");
        assert_eq!(error.offset, 128);
        assert!(stream.next().is_none());
    }
}

struct Broken;

impl Read for Broken {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
        Err(io::Error::other("broken pipe"))
    }
}

#[test]
fn reader_does_not_probe_the_next_object_and_fuses_on_io_errors() {
    let source = Cursor::new(b"{\"id\":1}").chain(Broken);
    let mut stream = json::stream_reader::<Row, _>(BufReader::new(source));
    assert_eq!(stream.next(), Some(Ok(Row { id: 1 })));
    let error = stream.next().unwrap().unwrap_err();
    assert_eq!(error.offset, 8);
    assert!(error.message.contains("I/O"));
    assert!(stream.next().is_none());
    let partial = Cursor::new(b"{\n\"id\":").chain(Broken);
    let mut stream = json::stream_reader::<Row, _>(BufReader::new(partial));
    let error = stream.next().unwrap().unwrap_err();
    assert_eq!((error.offset, error.line, error.column), (7, 2, 6));
    assert!(stream.next().is_none());
}

#[test]
fn framing_errors_stop_before_unrelated_bytes() {
    for (input, offset) in [("[}rest", 1), ("\"bad\nrest", 4), ("1,2,3", 1)] {
        let mut reader = Cursor::new(input.as_bytes());
        let mut values = json::stream_reader::<String, _>(&mut reader);
        let error = values.next().unwrap().unwrap_err();
        assert_eq!(error.offset, offset);
        assert_eq!(values.byte_offset(), offset);
        assert!(values.next().is_none());
        assert_eq!(reader.position() as usize, offset);
    }
}

#[test]
fn interrupted_reads_resume_mid_string() {
    struct Intermittent<'a> {
        bytes: &'a [u8],
        interrupt: bool,
    }
    impl Read for Intermittent<'_> {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            self.interrupt = !self.interrupt;
            if self.interrupt {
                Err(io::ErrorKind::Interrupted.into())
            } else {
                self.bytes.read(out)
            }
        }
    }
    let source = Intermittent {
        bytes: "\"🚀\"".as_bytes(),
        interrupt: false,
    };
    let mut docs = json::stream_reader::<String, _>(BufReader::with_capacity(1, source));
    assert_eq!(docs.next().unwrap().unwrap(), "🚀");
    assert!(docs.next().is_none());
}

#[test]
fn array_scalars_need_a_boundary_before_yielding() {
    for s in ["[truefalse]", "[true{}]", "[true\"x\"]"] {
        let bytes = s.as_bytes();
        fails_once(
            json::stream_array_reader::<bool, _>(chunks(s, 1))
                .unwrap()
                .take(1),
        );
        fails_once(json::stream_array::<bool>(s).unwrap().take(1));
        fails_once(json::stream_array_slice::<bool>(bytes).unwrap().take(1));
    }
}

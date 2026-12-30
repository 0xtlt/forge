//! Keep declarations separate from ordinary values until the whole document
//! has been read. An implicit parent may receive a header once. A dotted key
//! creates a defined table. An inline table is a sealed leaf.
use crate::{Data, Error, Result, Segment, Value, LIMIT};
use forge_serde::select::Select;
use std::borrow::Cow;
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Declaration {
    Implicit,
    Dotted,
    Header,
    Array,
}

pub struct Table<'a> {
    pos: usize,
    pub depth: usize,
    kind: Declaration,
    fields: Vec<(Cow<'a, str>, Item<'a>)>,
    index: Option<HashMap<Cow<'a, str>, usize>>,
}

enum Item<'a> {
    Value(Value<'a>),
    Table(Table<'a>),
    Array(Tables<'a>),
}

// A later header can extend only the latest member of an array of
// tables. During projection, finish the previous member as soon as the
// next one starts, retaining at most one result and one live declaration.
#[derive(Default)]
struct Tables<'a> {
    entries: Vec<Table<'a>>,
    index: usize,
    selected: Option<Value<'a>>,
}

impl<'a> Tables<'a> {
    fn close_previous(&mut self, select: impl Select) {
        if let Some(table) = self.entries.pop() {
            let child = select.child(Segment::Index(self.index));
            if child.keep() {
                self.selected = Some(table.finish(child));
            }
            self.index += 1;
        }
    }

    fn finish(mut self, select: impl Select) -> Value<'a> {
        let pos = self.entries[0].pos;
        let values = if select.complete() {
            self.entries.into_iter().map(|t| t.finish(())).collect()
        } else {
            self.close_previous(select);
            self.selected.into_iter().collect()
        };
        Value::new(pos, Data::Seq(values))
    }
}

impl<'a> Table<'a> {
    pub fn new(pos: usize, depth: usize, kind: Declaration) -> Self {
        Self {
            pos,
            depth,
            kind,
            fields: Vec::new(),
            index: None,
        }
    }

    fn find(&self, key: &str) -> Option<usize> {
        if let Some(index) = &self.index {
            index.get(key).copied()
        } else {
            self.fields.iter().position(|(name, _)| name == key)
        }
    }

    fn ensure_index(&mut self) -> &mut HashMap<Cow<'a, str>, usize> {
        self.index.get_or_insert_with(|| {
            self.fields
                .iter()
                .enumerate()
                .map(|(i, (k, _))| (k.clone(), i))
                .collect()
        })
    }

    fn push(&mut self, key: Cow<'a, str>, item: Item<'a>) -> usize {
        let i = self.fields.len();
        if i == 32 {
            self.ensure_index();
        }
        if let Some(index) = &mut self.index {
            index.insert(key.clone(), i);
        }
        self.fields.push((key, item));
        i
    }

    pub fn insert(
        &mut self,
        key: Cow<'a, str>,
        value: Value<'a>,
        src: &[u8],
        pos: usize,
        select: impl Select,
    ) -> Result<()> {
        if self.find(&key).is_some() {
            return Err(Error::at(src, pos, "duplicate key or table"));
        }
        if select.keep() {
            self.push(key, Item::Value(value));
        } else {
            // A discarded leaf is still sealed. Keep only its name, with
            // an index outside the fields vector, for conflict detection.
            self.ensure_index().insert(key, usize::MAX);
        }
        Ok(())
    }

    pub fn open(
        &mut self,
        key: Cow<'a, str>,
        kind: Declaration,
        src: &[u8],
        pos: usize,
        select: &mut impl Select,
    ) -> Result<&mut Self> {
        use Declaration::*;
        let error = |msg| Error::at(src, pos, msg);
        let depth = self.depth + 1 + usize::from(kind == Array);
        if depth > LIMIT {
            return Err(error("nesting limit exceeded"));
        }
        *select = select.child(Segment::Key(&key));
        let (i, fresh) = if let Some(i) = self.find(&key) {
            (i, false)
        } else {
            let item = if kind == Array {
                Item::Array(Tables::default())
            } else {
                Item::Table(Self::new(pos, depth, kind))
            };
            (self.push(key, item), true)
        };
        let sealed = || error("cannot redefine a key or extend a sealed value");
        let (_, item) = self.fields.get_mut(i).ok_or_else(sealed)?;
        match item {
            Item::Table(table) => {
                match (kind, table.kind) {
                    _ if fresh => {}
                    (Implicit, _) | (Dotted, Dotted) => {}
                    (Header | Dotted, Implicit) => {
                        table.kind = kind;
                    }
                    _ => return Err(error("table is already defined")),
                }
                Ok(table)
            }
            Item::Array(tables) if kind == Array || kind == Implicit => {
                if kind == Array {
                    if !select.complete() {
                        tables.close_previous(*select);
                    }
                    tables.entries.push(Self::new(pos, depth, Array));
                }
                *select = select.child(Segment::Index(tables.index));
                tables
                    .entries
                    .last_mut()
                    .ok_or_else(|| error("empty table array"))
            }
            _ => Err(sealed()),
        }
    }

    pub fn finish(mut self, select: impl Select) -> Value<'a> {
        if !select.complete() {
            self.fields
                .retain(|(key, _)| select.child(Segment::Key(key)).keep());
        }
        let fields = self
            .fields
            .into_iter()
            .map(|(key, item)| {
                let child = select.child(Segment::Key(&key));
                let value = match item {
                    Item::Value(v) => v,
                    Item::Table(t) => t.finish(child),
                    Item::Array(tables) => tables.finish(child),
                };
                (key, value)
            })
            .collect();
        Value::new(self.pos, Data::Map(fields))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_releases_past_tables_and_keeps_the_match() {
        let input = b"[[items]]";
        let mut root = Table::new(0, 0, Declaration::Header);
        let path = [Segment::Key("items"), Segment::Index(2)];
        for i in 0..100 {
            let mut branch = Some(path.as_slice());
            let table = root
                .open("items".into(), Declaration::Array, input, 2, &mut branch)
                .unwrap();
            assert_eq!(branch.keep(), i == 2);
            table
                .insert(
                    "n".into(),
                    Value::new(i, Data::Bool(true)),
                    input,
                    0,
                    branch,
                )
                .unwrap();
            let Item::Array(tables) = &root.fields[0].1 else {
                unreachable!()
            };
            assert_eq!(tables.entries.len(), 1);
        }
        let projected = root.finish(Some(path.as_slice()));
        assert_eq!(projected["items"].as_array().unwrap().len(), 1);
        assert_eq!(projected["items"][0]["n"].offset, 2);
    }
}

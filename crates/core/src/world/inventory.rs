use super::World;
use serde::Serialize;
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ColumnInventory {
    pub name: &'static str,
    pub keys: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TableInventory {
    pub name: &'static str,
    pub rows: usize,
    pub room: usize,
    pub bytes: usize,
    pub columns: Vec<ColumnInventory>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Inventory {
    pub tables: Vec<TableInventory>,
}

impl World {
    pub fn inventory(&self) -> Inventory {
        let seating = self.tables.seating();
        let tables = self.tables.values();
        let tables = tables.filter(|table| !seating.contains(table.schema.name));
        Inventory {
            tables: tables
                .map(|table| TableInventory {
                    name: table.schema.name,
                    rows: table.rows,
                    room: table.stride,
                    bytes: match table.schema.columns.is_empty() {
                        true => 0,
                        false => self.table_words(table.schema.name) * size_of::<u32>(),
                    },
                    columns: self
                        .tables
                        .logical(table)
                        .spans()
                        .iter()
                        .map(|span| ColumnInventory {
                            name: span.column.name,
                            keys: span.keys(),
                        })
                        .collect(),
                })
                .collect(),
        }
    }
}

impl fmt::Display for ColumnInventory {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.keys {
            1 => formatter.write_str(self.name),
            keys => write!(formatter, "{}[{keys}]", self.name),
        }
    }
}

impl fmt::Display for Inventory {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.tables.iter().try_for_each(|table| {
            let columns = table.columns.iter().map(ColumnInventory::to_string);
            writeln!(
                formatter,
                "{}: {} rows, room for {}, {} bytes\n    {}",
                table.name,
                table.rows,
                table.room,
                table.bytes,
                columns.collect::<Vec<_>>().join(", ")
            )
        })
    }
}

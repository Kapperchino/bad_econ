use super::{
    AccessScope, ConfigId, Gift, IndexId, ResourceTouch, Spare, StandIns, Survey, SystemParam,
    TallyUse, Unit, View,
};
use cubecl::prelude::*;

impl<P: SystemParam> SystemParam for ComptimeOption<P> {
    fn tables() -> Vec<&'static str> {
        P::tables()
    }

    fn opened() -> Vec<&'static str> {
        P::opened()
    }

    fn scope(scope: &dyn Fn(View) -> AccessScope) -> AccessScope {
        P::scope(scope)
    }

    fn loose(scope: &dyn Fn(View) -> AccessScope) -> Vec<&'static str> {
        P::loose(scope)
    }

    fn spare() -> Spare {
        let resources = P::resources().into_iter().filter_map(|touch| touch.source);
        let indexed = P::indexes().into_iter().map(|index| index.column.table);
        Spare {
            tables: P::tables().into_iter().chain(indexed).collect(),
            configs: P::configs().into_iter().chain(resources).collect(),
        }
    }

    fn resources() -> Vec<ResourceTouch> {
        P::resources()
    }

    fn looks() -> Vec<&'static str> {
        P::looks()
    }

    fn tallies() -> Vec<TallyUse> {
        P::tallies()
    }

    fn configs() -> Vec<ConfigId> {
        P::configs()
    }

    fn indexes() -> Vec<IndexId> {
        P::indexes()
    }

    fn surveys() -> Vec<Survey> {
        P::surveys()
    }

    fn gifts() -> Vec<Gift> {
        P::gifts()
    }

    fn stand_ins() -> StandIns {
        P::stand_ins()
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        let tables = P::tables().into_iter().map(String::from);
        let indexes = P::indexes().into_iter().map(|index| index.label());
        match tables
            .chain(indexes)
            .all(|part| unit.arguments.holds(&part))
        {
            true => ComptimeOptionExpand::Some(P::fetch(unit)),
            false => ComptimeOptionExpand::None,
        }
    }
}

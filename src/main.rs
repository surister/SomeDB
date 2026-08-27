use std::sync::Arc;

use anyhow::{Result, anyhow};
use datafusion::arrow::array::{Int64Array, RecordBatch, UInt64Array};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::datasource::MemTable;
use datafusion::prelude::{SessionConfig, SessionContext};
use vortex::VortexSessionDefault;
use vortex::array::arrays::struct_::StructArrayExt;
use vortex::array::arrays::{PrimitiveArray, StructArray};
use vortex::array::builtins::ExprBuiltins;
use vortex::array::expr::{and, gt, lit, root, select};
use vortex::array::stream::ArrayStreamExt;
use vortex::array::validity::Validity;
use vortex::array::{IntoArray, VortexSessionExecute};
use vortex::buffer::{ByteBufferMut, buffer};
use vortex::compressor::BtrBlocksCompressor;
use vortex::dtype::FieldNames;
use vortex::error::VortexResult;
use vortex::file::{OpenOptionsSessionExt, WriteOptionsSessionExt};
use vortex::io::session::RuntimeSessionExt;
use vortex::session::VortexSession;

#[tokio::main]
async fn main() -> Result<()> {
    let session = VortexSession::default().with_tokio();
    let vortex_table = make_sensor_table()?;

    println!("vortex dtype: {}", vortex_table.dtype());
    println!("vortex rows: {}", vortex_table.len());

    let mut exec = session.create_execution_ctx();
    let compressed = BtrBlocksCompressor::default().compress(&vortex_table, &mut exec)?;
    println!(
        "compressed in memory: {} -> {} bytes ({:?})",
        vortex_table.nbytes(),
        compressed.nbytes(),
        compressed.encoding_id()
    );

    let mut bytes = ByteBufferMut::empty();
    let summary = session
        .write_options()
        .write(
            &mut bytes,
            vortex_table.clone().into_array().to_array_stream(),
        )
        .await?;
    println!(
        "vortex file: {} rows, {} bytes",
        summary.row_count(),
        summary.size()
    );

    let file = session.open_options().open_buffer(bytes)?;
    let projected_hot_rows = scan_hot_sensor_values(&session, file).await?;
    let filtered_batch = vortex_struct_to_datafusion_batch(&session, projected_hot_rows)?;
    println!("rows after Vortex pushdown: {}", filtered_batch.num_rows());

    let ctx = SessionContext::new_with_config(
        SessionConfig::new()
            .with_target_partitions(4)
            .with_batch_size(4),
    );
    let table = MemTable::try_new(filtered_batch.schema(), vec![vec![filtered_batch]])?;
    ctx.register_table("sensor_readings", Arc::new(table))?;

    let df = ctx
        .sql(
            "select region_id, count(*) as n, avg(temp) as avg_temp
             from sensor_readings
             group by region_id
             order by region_id",
        )
        .await?;

    df.show().await?;

    Ok(())
}

fn make_sensor_table() -> VortexResult<vortex::array::ArrayRef> {
    let sensor_ids =
        PrimitiveArray::new(buffer![1_u64, 2, 3, 4, 5, 6, 7, 8], Validity::NonNullable);
    let region_ids = PrimitiveArray::new(
        buffer![10_u64, 10, 20, 20, 30, 30, 10, 20],
        Validity::NonNullable,
    );
    let temps = PrimitiveArray::new(
        buffer![64_i64, 72, 80, 69, 90, 75, 73, 67],
        Validity::NonNullable,
    );

    StructArray::try_new(
        FieldNames::from(["sensor_id", "region_id", "temp"]),
        vec![
            sensor_ids.into_array(),
            region_ids.into_array(),
            temps.into_array(),
        ],
        8,
        Validity::NonNullable,
    )
    .map(IntoArray::into_array)
}

async fn scan_hot_sensor_values(
    _session: &VortexSession,
    file: vortex::file::VortexFile,
) -> VortexResult<vortex::array::ArrayRef> {
    let dtype = file.dtype();
    let projection = select(["region_id", "temp"], root())
        .optimize_recursive(dtype)?
        .bind(dtype)?;

    let temp = root().get_item("temp")?;
    let sensor_id = root().get_item("sensor_id")?;
    let filter = and(gt(temp, lit(70_i64)), gt(sensor_id, lit(2_u64)))
        .optimize_recursive(dtype)?
        .bind(dtype)?;

    file.scan()?
        .with_projection(projection)
        .with_filter(filter)
        .into_array_stream()?
        .read_all()
        .await
}

fn vortex_struct_to_datafusion_batch(
    session: &VortexSession,
    array: vortex::array::ArrayRef,
) -> Result<RecordBatch> {
    let mut ctx = session.create_execution_ctx();
    let rows = array.execute::<StructArray>(&mut ctx)?;

    let region_ids = rows
        .unmasked_field_by_name("region_id")?
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)?
        .to_buffer::<u64>()
        .as_slice()
        .to_vec();
    let temps = rows
        .unmasked_field_by_name("temp")?
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)?
        .to_buffer::<i64>()
        .as_slice()
        .to_vec();

    if region_ids.len() != temps.len() {
        return Err(anyhow!("Vortex projected columns have different lengths"));
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("region_id", DataType::UInt64, false),
        Field::new("temp", DataType::Int64, false),
    ]));

    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(UInt64Array::from(region_ids)),
            Arc::new(Int64Array::from(temps)),
        ],
    )?)
}

import json
import time
import csv
import logging
from datetime import datetime
from kafka import KafkaProducer
from kafka.errors import KafkaError

# ================= CONFIG =================
BOOTSTRAP_SERVERS = "127.0.0.1:9092"
TOPIC = "patients-data"
CSV_FILE = "data/patients_10k_realistic.csv"

# ================= LOGGING =================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


class KafkaDataProducer:
    def __init__(self, bootstrap_servers, topic):
        self.topic = topic

        self.producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            acks="all",
            retries=5,
            linger_ms=10,
            batch_size=16384
        )

        logger.info(f"Kafka Producer initialized | topic={topic}")

    # ================= READ CSV =================
    def read_csv(self, file_path):
        try:
            with open(file_path, mode="r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # enrich data
                    row["event_time"] = datetime.utcnow().isoformat()
                    yield row
        except Exception as e:
            logger.error(f"Read CSV error: {e}")
            raise

    # ================= SEND =================
    def send(self, data):
        try:
            future = self.producer.send(self.topic, value=data)

            # synchronous (for debug)
            record_metadata = future.get(timeout=10)

            logger.info(
                f"Sent -> topic={record_metadata.topic}, "
                f"partition={record_metadata.partition}, "
                f"offset={record_metadata.offset}"
            )

        except KafkaError as e:
            logger.error(f"Kafka send error: {e}")

    # ================= STREAM =================
    def _save_start_offset(self, topic: str):
        """Lưu offset hiện tại (trước khi push) để consumer biết bắt đầu từ đâu."""
        from kafka import KafkaConsumer, TopicPartition
        tmp = KafkaConsumer(bootstrap_servers=self.producer.config["bootstrap_servers"])
        tp  = TopicPartition(topic, 0)
        tmp.assign([tp])
        tmp.seek_to_end(tp)
        offset = tmp.position(tp)
        tmp.close()
        with open(".last_push_offset", "w") as f:
            f.write(str(offset))
        logger.info(f"Start offset saved: {offset}")

    def stream(self, file_path, limit: int = None):
        logger.info(f"Start streaming... (limit={limit or 'all'})")
        self._save_start_offset(self.topic)
        count = 0
        try:
            for record in self.read_csv(file_path):
                self.send(record)
                count += 1
                if limit and count >= limit:
                    break

        except KeyboardInterrupt:
            logger.info("Stopped by user")

        finally:
            self.producer.flush()
            self.producer.close()
            logger.info("Producer closed")


# ================= MAIN =================
def main():
    producer = KafkaDataProducer(
        bootstrap_servers=BOOTSTRAP_SERVERS,
        topic=TOPIC
    )

    producer.stream(CSV_FILE, limit=1000)


if __name__ == "__main__":
    main()
"""
CSVLogger: дописывание в лог прогона и продолжение с другим набором столбцов.

    pytest tests/test_csv_logger.py
"""
import pandas as pd

from train import CSVLogger


def test_appends_under_same_header(tmp_path):
    path = tmp_path / 'log_val.csv'
    CSVLogger(path, preamble='run').log({'epoch': 1, 'Recall@50': 0.1})
    CSVLogger(path, preamble='run').log({'epoch': 2, 'Recall@50': 0.2})      # продолжение прогона
    df = pd.read_csv(path, comment='#')
    assert df['epoch'].tolist() == [1, 2] and list(df.columns) == ['epoch', 'Recall@50']


def test_new_columns_rotate_old_log(tmp_path):
    """Код оценки поменялся между запусками: прежний лог уходит в log_val.1.csv, новый читается целиком."""
    path = tmp_path / 'log_val.csv'
    CSVLogger(path, preamble='run').log({'epoch': 5, 'HR@50_old': 0.1, 'NewShare@50': 0.2})
    logger = CSVLogger(path, preamble='run')
    logger.log({'epoch': 10, 'HR@50': 0.3, 'Recall@50': 0.05})
    logger.log({'epoch': 15, 'HR@50': 0.4, 'Recall@50': 0.06})
    old = pd.read_csv(tmp_path / 'log_val.1.csv', comment='#')
    new = pd.read_csv(path, comment='#')
    assert old['epoch'].tolist() == [5] and 'NewShare@50' in old
    assert new['epoch'].tolist() == [10, 15] and list(new.columns) == ['epoch', 'HR@50', 'Recall@50']

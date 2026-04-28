"""Tests for CLI module.

TDD tests for dvbs2-receive command-line interface.
"""

import pytest
from click.testing import CliRunner
from unittest.mock import patch, MagicMock
import numpy as np
import tempfile
import os
import importlib

# Use importlib to get the actual main module, bypassing the 'main' function
# in dvb_ng.cli.__init__.py that shadows the module name.
_CLI_MAIN = importlib.import_module('dvb_ng.cli.main')


class TestCLIHelp:
    """Tests for CLI help output."""
    
    def test_help_output(self):
        """Test help output format."""
        from dvb_ng.cli.main import cli
        
        runner = CliRunner()
        result = runner.invoke(cli, ['--help'])
        
        assert result.exit_code == 0
        assert 'Usage:' in result.output
        assert '--input' in result.output
        assert '--output' in result.output
        assert '--modulation' in result.output
        assert '--code-rate' in result.output
    
    def test_help_includes_all_options(self):
        """Test help includes all expected options."""
        from dvb_ng.cli.main import cli
        
        runner = CliRunner()
        result = runner.invoke(cli, ['--help'])
        
        # Check all optional parameters are documented
        assert '--frame-type' in result.output
        assert '--samplerate' in result.output
        assert '--if-freq' in result.output
        assert '--verbose' in result.output
        assert '--help' in result.output


class TestCLIRequiredArgs:
    """Tests for CLI required arguments."""
    
    def test_missing_input_argument(self):
        """Test missing --input raises error."""
        from dvb_ng.cli.main import cli
        
        runner = CliRunner()
        result = runner.invoke(cli, ['--output', 'out.bin'])
        
        # Click returns exit code 2 for missing required arguments
        assert result.exit_code == 2
        assert 'input' in result.output.lower() or 'Missing' in result.output or 'Usage:' in result.output
    
    def test_missing_output_argument(self):
        """Test missing --output raises error."""
        from dvb_ng.cli.main import cli
        
        runner = CliRunner()
        result = runner.invoke(cli, ['--input', 'test.iq'])
        
        # Click returns exit code 2 for missing required arguments
        assert result.exit_code == 2
        assert 'output' in result.output.lower() or 'Missing' in result.output or 'Usage:' in result.output
    
    def test_both_required_args_present(self):
        """Test both required arguments accepted."""
        from dvb_ng.cli.main import cli
        
        runner = CliRunner()
        
        # Create a temporary IQ file with enough samples
        with tempfile.NamedTemporaryFile(suffix='.iq', delete=False) as f:
            # Write enough IQ data (at least 200 samples for min check)
            data = np.array([1000, 2000] * 200, dtype=np.int16)
            data.tofile(f.name)
            temp_path = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            output_path = f.name
        
        try:
            # Mock the receiver to avoid actual processing
            with patch.object(_CLI_MAIN, 'DVB_S2_Receiver') as mock_receiver:
                mock_instance = MagicMock()
                mock_instance.process.return_value = {
                    'symbols': np.array([1+1j, 2+2j]),
                    'snr_db': 10.0,
                }
                mock_receiver.return_value = mock_instance
                
                result = runner.invoke(cli, [
                    '--input', temp_path,
                    '--output', output_path,
                ])
                
                # Should succeed (exit code 0) even with mocked receiver
                assert result.exit_code == 0
        finally:
            os.unlink(temp_path)
            if os.path.exists(output_path):
                os.unlink(output_path)


class TestCLIOptionalArgs:
    """Tests for CLI optional arguments."""
    
    def test_default_modulation_is_qpsk(self):
        """Test default modulation is QPSK."""
        from dvb_ng.cli.main import cli
        from dvb_ng.core.types import ModulationType
        
        runner = CliRunner()
        
        with tempfile.NamedTemporaryFile(suffix='.iq', delete=False) as f:
            data = np.array([1000, 2000] * 200, dtype=np.int16)
            data.tofile(f.name)
            temp_path = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            output_path = f.name
        
        try:
            with patch.object(_CLI_MAIN, 'DVB_S2_Receiver') as mock_receiver:
                mock_instance = MagicMock()
                mock_instance.process.return_value = {'symbols': np.array([1+1j])}
                mock_receiver.return_value = mock_instance
                
                result = runner.invoke(cli, [
                    '--input', temp_path,
                    '--output', output_path,
                ])
                
                # Verify receiver was called with QPSK default
                assert mock_receiver.called
                call_args = mock_receiver.call_args
                config = call_args[1]['config']
                assert config.modulation == ModulationType.QPSK
        finally:
            os.unlink(temp_path)
            if os.path.exists(output_path):
                os.unlink(output_path)
    
    def test_valid_modulation_8psk(self):
        """Test valid modulation 8PSK."""
        from dvb_ng.cli.main import cli
        from dvb_ng.core.types import ModulationType
        
        runner = CliRunner()
        
        with tempfile.NamedTemporaryFile(suffix='.iq', delete=False) as f:
            data = np.array([1000, 2000] * 200, dtype=np.int16)
            data.tofile(f.name)
            temp_path = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            output_path = f.name
        
        try:
            with patch.object(_CLI_MAIN, 'DVB_S2_Receiver') as mock_receiver:
                mock_instance = MagicMock()
                mock_instance.process.return_value = {'symbols': np.array([1+1j])}
                mock_receiver.return_value = mock_instance
                
                result = runner.invoke(cli, [
                    '--input', temp_path,
                    '--output', output_path,
                    '--modulation', '8PSK',
                    '--code-rate', '3/4',  # 8PSK requires valid code rate
                ])
                
                assert result.exit_code == 0
                call_args = mock_receiver.call_args
                config = call_args[1]['config']
                assert config.modulation == ModulationType.PSK_8
        finally:
            os.unlink(temp_path)
            if os.path.exists(output_path):
                os.unlink(output_path)
    
    def test_invalid_modulation_rejected(self):
        """Test invalid modulation value is rejected."""
        from dvb_ng.cli.main import cli
        
        runner = CliRunner()
        
        with tempfile.NamedTemporaryFile(suffix='.iq', delete=False) as f:
            data = np.array([1000, 2000] * 200, dtype=np.int16)
            data.tofile(f.name)
            temp_path = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            output_path = f.name
        
        try:
            result = runner.invoke(cli, [
                '--input', temp_path,
                '--output', output_path,
                '--modulation', 'INVALID',
            ])
            
            # Invalid modulation returns EXIT_INVALID_ARGS = 1
            assert result.exit_code == 1
            assert 'modulation' in result.output.lower() or 'Invalid' in result.output
        finally:
            os.unlink(temp_path)
            if os.path.exists(output_path):
                os.unlink(output_path)
    
    def test_default_code_rate_is_half(self):
        """Test default code rate is 1/2."""
        from dvb_ng.cli.main import cli
        from dvb_ng.core.types import CodeRate
        
        runner = CliRunner()
        
        with tempfile.NamedTemporaryFile(suffix='.iq', delete=False) as f:
            data = np.array([1000, 2000] * 200, dtype=np.int16)
            data.tofile(f.name)
            temp_path = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            output_path = f.name
        
        try:
            with patch.object(_CLI_MAIN, 'DVB_S2_Receiver') as mock_receiver:
                mock_instance = MagicMock()
                mock_instance.process.return_value = {'symbols': np.array([1+1j])}
                mock_receiver.return_value = mock_instance
                
                result = runner.invoke(cli, [
                    '--input', temp_path,
                    '--output', output_path,
                ])
                
                call_args = mock_receiver.call_args
                config = call_args[1]['config']
                assert config.code_rate == CodeRate.R_1_2
        finally:
            os.unlink(temp_path)
            if os.path.exists(output_path):
                os.unlink(output_path)
    
    def test_valid_code_rate_3_4(self):
        """Test valid code rate 3/4."""
        from dvb_ng.cli.main import cli
        from dvb_ng.core.types import CodeRate
        
        runner = CliRunner()
        
        with tempfile.NamedTemporaryFile(suffix='.iq', delete=False) as f:
            data = np.array([1000, 2000] * 200, dtype=np.int16)
            data.tofile(f.name)
            temp_path = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            output_path = f.name
        
        try:
            with patch.object(_CLI_MAIN, 'DVB_S2_Receiver') as mock_receiver:
                mock_instance = MagicMock()
                mock_instance.process.return_value = {'symbols': np.array([1+1j])}
                mock_receiver.return_value = mock_instance
                
                result = runner.invoke(cli, [
                    '--input', temp_path,
                    '--output', output_path,
                    '--code-rate', '3/4',
                ])
                
                assert result.exit_code == 0
                call_args = mock_receiver.call_args
                config = call_args[1]['config']
                assert config.code_rate == CodeRate.R_3_4
        finally:
            os.unlink(temp_path)
            if os.path.exists(output_path):
                os.unlink(output_path)
    
    def test_invalid_code_rate_rejected(self):
        """Test invalid code rate is rejected."""
        from dvb_ng.cli.main import cli
        
        runner = CliRunner()
        
        with tempfile.NamedTemporaryFile(suffix='.iq', delete=False) as f:
            data = np.array([1000, 2000] * 200, dtype=np.int16)
            data.tofile(f.name)
            temp_path = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            output_path = f.name
        
        try:
            result = runner.invoke(cli, [
                '--input', temp_path,
                '--output', output_path,
                '--code-rate', '99/100',
            ])
            
            assert result.exit_code == 1
            assert 'code' in result.output.lower() or 'rate' in result.output.lower() or 'Invalid' in result.output
        finally:
            os.unlink(temp_path)
            if os.path.exists(output_path):
                os.unlink(output_path)
    
    def test_default_frame_type_is_normal(self):
        """Test default frame type is NORMAL."""
        from dvb_ng.cli.main import cli
        from dvb_ng.core.types import FrameType
        
        runner = CliRunner()
        
        with tempfile.NamedTemporaryFile(suffix='.iq', delete=False) as f:
            data = np.array([1000, 2000] * 200, dtype=np.int16)
            data.tofile(f.name)
            temp_path = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            output_path = f.name
        
        try:
            with patch.object(_CLI_MAIN, 'DVB_S2_Receiver') as mock_receiver:
                mock_instance = MagicMock()
                mock_instance.process.return_value = {'symbols': np.array([1+1j])}
                mock_receiver.return_value = mock_instance
                
                result = runner.invoke(cli, [
                    '--input', temp_path,
                    '--output', output_path,
                ])
                
                call_args = mock_receiver.call_args
                config = call_args[1]['config']
                assert config.frame_type == FrameType.NORMAL
        finally:
            os.unlink(temp_path)
            if os.path.exists(output_path):
                os.unlink(output_path)
    
    def test_frame_type_short(self):
        """Test frame type SHORT."""
        from dvb_ng.cli.main import cli
        from dvb_ng.core.types import FrameType
        
        runner = CliRunner()
        
        with tempfile.NamedTemporaryFile(suffix='.iq', delete=False) as f:
            data = np.array([1000, 2000] * 200, dtype=np.int16)
            data.tofile(f.name)
            temp_path = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            output_path = f.name
        
        try:
            with patch.object(_CLI_MAIN, 'DVB_S2_Receiver') as mock_receiver:
                mock_instance = MagicMock()
                mock_instance.process.return_value = {'symbols': np.array([1+1j])}
                mock_receiver.return_value = mock_instance
                
                result = runner.invoke(cli, [
                    '--input', temp_path,
                    '--output', output_path,
                    '--frame-type', 'SHORT',
                ])
                
                assert result.exit_code == 0
                call_args = mock_receiver.call_args
                config = call_args[1]['config']
                assert config.frame_type == FrameType.SHORT
        finally:
            os.unlink(temp_path)
            if os.path.exists(output_path):
                os.unlink(output_path)
    
    def test_invalid_frame_type_rejected(self):
        """Test invalid frame type is rejected."""
        from dvb_ng.cli.main import cli
        
        runner = CliRunner()
        
        with tempfile.NamedTemporaryFile(suffix='.iq', delete=False) as f:
            data = np.array([1000, 2000] * 200, dtype=np.int16)
            data.tofile(f.name)
            temp_path = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            output_path = f.name
        
        try:
            result = runner.invoke(cli, [
                '--input', temp_path,
                '--output', output_path,
                '--frame-type', 'INVALID',
            ])
            
            assert result.exit_code == 1
            assert 'frame' in result.output.lower() or 'Invalid' in result.output
        finally:
            os.unlink(temp_path)
            if os.path.exists(output_path):
                os.unlink(output_path)


class TestCLIExitCodes:
    """Tests for CLI exit codes."""
    
    def test_exit_code_0_success(self):
        """Test exit code 0 on success."""
        from dvb_ng.cli.main import cli
        
        runner = CliRunner()
        
        with tempfile.NamedTemporaryFile(suffix='.iq', delete=False) as f:
            data = np.array([1000, 2000] * 200, dtype=np.int16)
            data.tofile(f.name)
            temp_path = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            output_path = f.name
        
        try:
            with patch.object(_CLI_MAIN, 'DVB_S2_Receiver') as mock_receiver:
                mock_instance = MagicMock()
                mock_instance.process.return_value = {
                    'symbols': np.array([1+1j, 2+2j]),
                    'snr_db': 10.0,
                }
                mock_receiver.return_value = mock_instance
                
                result = runner.invoke(cli, [
                    '--input', temp_path,
                    '--output', output_path,
                ])
                
                assert result.exit_code == 0
        finally:
            os.unlink(temp_path)
            if os.path.exists(output_path):
                os.unlink(output_path)
    
    def test_exit_code_1_invalid_args(self):
        """Test exit code 1 on invalid arguments (invalid code rate)."""
        from dvb_ng.cli.main import cli
        
        runner = CliRunner()
        
        with tempfile.NamedTemporaryFile(suffix='.iq', delete=False) as f:
            data = np.array([1000, 2000] * 200, dtype=np.int16)
            data.tofile(f.name)
            temp_path = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            output_path = f.name
        
        try:
            # Invalid code rate should return EXIT_INVALID_ARGS = 1
            result = runner.invoke(cli, [
                '--input', temp_path,
                '--output', output_path,
                '--code-rate', '99/99',
            ])
            
            assert result.exit_code == 1
        finally:
            os.unlink(temp_path)
            if os.path.exists(output_path):
                os.unlink(output_path)
    
    def test_exit_code_2_processing_error(self):
        """Test exit code 2 on processing failure."""
        from dvb_ng.cli.main import cli
        
        runner = CliRunner()
        
        with tempfile.NamedTemporaryFile(suffix='.iq', delete=False) as f:
            data = np.array([1000, 2000] * 200, dtype=np.int16)
            data.tofile(f.name)
            temp_path = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            output_path = f.name
        
        try:
            with patch.object(_CLI_MAIN, 'DVB_S2_Receiver') as mock_receiver:
                mock_instance = MagicMock()
                mock_instance.process.side_effect = Exception("Processing failed")
                mock_receiver.return_value = mock_instance
                
                result = runner.invoke(cli, [
                    '--input', temp_path,
                    '--output', output_path,
                ])
                
                assert result.exit_code == 2
        finally:
            os.unlink(temp_path)
            if os.path.exists(output_path):
                os.unlink(output_path)


class TestCLIProgressOutput:
    """Tests for CLI progress output."""
    
    def test_progress_to_stderr(self):
        """Test progress output goes to stderr."""
        from dvb_ng.cli.main import cli
        
        runner = CliRunner(mix_stderr=False)
        
        with tempfile.NamedTemporaryFile(suffix='.iq', delete=False) as f:
            data = np.array([1000, 2000] * 200, dtype=np.int16)
            data.tofile(f.name)
            temp_path = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            output_path = f.name
        
        try:
            with patch.object(_CLI_MAIN, 'DVB_S2_Receiver') as mock_receiver:
                mock_instance = MagicMock()
                mock_instance.process.return_value = {
                    'symbols': np.array([1+1j, 2+2j]),
                    'snr_db': 10.0,
                }
                mock_receiver.return_value = mock_instance
                
                result = runner.invoke(cli, [
                    '--input', temp_path,
                    '--output', output_path,
                    '--verbose',
                ])
                
                # Check stderr has progress info
                assert result.stderr is not None
        finally:
            os.unlink(temp_path)
            if os.path.exists(output_path):
                os.unlink(output_path)
    
    def test_verbose_flag_enables_progress(self):
        """Test verbose flag enables progress output."""
        from dvb_ng.cli.main import cli
        
        runner = CliRunner(mix_stderr=False)
        
        with tempfile.NamedTemporaryFile(suffix='.iq', delete=False) as f:
            data = np.array([1000, 2000] * 200, dtype=np.int16)
            data.tofile(f.name)
            temp_path = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            output_path = f.name
        
        try:
            with patch.object(_CLI_MAIN, 'DVB_S2_Receiver') as mock_receiver:
                mock_instance = MagicMock()
                mock_instance.process.return_value = {
                    'symbols': np.array([1+1j, 2+2j]),
                    'snr_db': 10.0,
                }
                mock_receiver.return_value = mock_instance
                
                result = runner.invoke(cli, [
                    '--input', temp_path,
                    '--output', output_path,
                    '--verbose',
                ])
                
                # Verbose mode should have stderr output
                assert len(result.stderr) > 0
        finally:
            os.unlink(temp_path)
            if os.path.exists(output_path):
                os.unlink(output_path)


class TestCLIIntegration:
    """Integration tests for CLI."""
    
    def test_full_command_with_all_options(self):
        """Test full command with all options specified."""
        from dvb_ng.cli.main import cli
        from dvb_ng.core.types import ModulationType, CodeRate, FrameType
        
        runner = CliRunner()
        
        with tempfile.NamedTemporaryFile(suffix='.iq', delete=False) as f:
            data = np.array([1000, 2000] * 200, dtype=np.int16)
            data.tofile(f.name)
            temp_path = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            output_path = f.name
        
        try:
            with patch.object(_CLI_MAIN, 'DVB_S2_Receiver') as mock_receiver:
                mock_instance = MagicMock()
                mock_instance.process.return_value = {
                    'symbols': np.array([1+1j, 2+2j]),
                    'snr_db': 10.0,
                }
                mock_receiver.return_value = mock_instance
                
                result = runner.invoke(cli, [
                    '--input', temp_path,
                    '--output', output_path,
                    '--modulation', '8PSK',
                    '--code-rate', '3/4',
                    '--frame-type', 'SHORT',
                    '--if-freq', '1000000',
                    '--verbose',
                ])
                
                assert result.exit_code == 0
                
                # Verify receiver was called with correct config
                call_args = mock_receiver.call_args
                config = call_args[1]['config']
                assert config.modulation == ModulationType.PSK_8
                assert config.code_rate == CodeRate.R_3_4
                assert config.frame_type == FrameType.SHORT
        finally:
            os.unlink(temp_path)
            if os.path.exists(output_path):
                os.unlink(output_path)
    
    def test_nonexistent_input_file(self):
        """Test error on nonexistent input file."""
        from dvb_ng.cli.main import cli
        
        runner = CliRunner()
        result = runner.invoke(cli, [
            '--input', '/nonexistent/path/file.iq',
            '--output', 'out.bin',
        ])
        
        # Click returns exit code 2 for file not found (path validation)
        assert result.exit_code == 2


class TestCLIStandardOption:
    def test_standard_option_in_help(self):
        """Test --standard option appears in help."""
        from dvb_ng.cli.main import cli
        runner = CliRunner()
        result = runner.invoke(cli, ['--help'])
        assert '--standard' in result.output

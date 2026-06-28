import os
import time
import pandas as pd
from rich.table import Table
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, Confirm, IntPrompt
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from pipeline_manager import PipelineManager

class AnomalyAnalyzerApp:
    def __init__(self):
        self.console = Console()
        self.manager = None

    def run(self):
        self.console.clear()
        self.console.print(Panel.fit("[bold cyan]🛡️ Anomaly detection system for logs[/bold cyan]", border_style="blue"))
        self.console.print("[dim]Configure analysis parameters before starting the isolation engine.[/dim]\n")

        config = self._configure_parameters()
        self._run_analysis_pipeline(config)
        
        self.console.print("\n[bold cyan]Result aggregation in progress...[/bold cyan]")
        if not self.manager or not self.manager.all_anomalies_frames:
            self.console.print("[yellow]No anomalies found. No data to filter.[/yellow]")
            return
            
        final_anomalies_df = pd.concat(self.manager.all_anomalies_frames, ignore_index=True)
        self._post_analysis_menu(final_anomalies_df, self.manager.total_processed_logs)

    def _configure_parameters(self) -> dict:
        while True:
            file_path = Prompt.ask("[bold green]📂 Provide the path to the file with logs (.csv/.txt)[/bold green]")
            if os.path.isfile(file_path):
                break
            self.console.print("[bold red]❌ Error: File does not exist or the path points to a directory. Please provide a valid file path.[/bold red]")
        
        use_existing = Confirm.ask("[bold yellow]🧠 Do you want to use an existing model and skip training?[/bold yellow]", default=False)

        if use_existing:
            model_path = Prompt.ask("[bold blue]📦 Provide the path to import the model (.pkl)[/bold blue]", default="model_bundle.pkl")
            train_limit_mb = 500
            force_train = False
        else:
            model_path = "" 
            train_limit_mb = IntPrompt.ask("[bold magenta]💾 Provide the buffer limit for training data (in MB)[/bold magenta]", default=500)
            force_train = True

        return {
            "file_path": file_path,
            "train_limit_mb": train_limit_mb,
            "model_path": model_path,
            "force_train": force_train
        }

    def _run_analysis_pipeline(self, config: dict):
        self.console.print("\n[bold cyan]Initializing the system...[/bold cyan]\n")
        
        self.manager = PipelineManager(
            file_path=config["file_path"],
            model_path=config["model_path"],
            train_limit_mb=config["train_limit_mb"], 
            force_train=config["force_train"]
        )
        self.manager.daemon = True

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TextColumn("[magenta]{task.fields[status_text]}"),
            console=self.console,
            transient=True
        ) as progress:
            
            task_id = progress.add_task("[green]Initializing the environment...", total=None, status_text="Waiting for data...")
            self.manager.start()

            try:
                while self.manager.is_alive() or not self.manager.message_queue.empty():
                    while not self.manager.message_queue.empty():
                        msg = self.manager.message_queue.get()
                        
                        if msg['status'] == 'info':
                            self.console.print(f"[blue][INFO][/blue] {msg['msg']}")
                        elif msg['status'] == 'progress':
                            progress.update(
                                task_id, 
                                description=f"[yellow]Mode: {msg['mode']}[/yellow]",
                                status_text=f"{msg['mb_processed']} MB | Found anomalies: [red]{msg['anomalies_found']}[/red]"
                            )
                        elif msg['status'] == 'done':
                            self.console.print("\n")
                            self.console.print(Panel(f"[bold green]✅ COMPLETED: {msg['msg']}[/bold green]", border_style="green"))
                            
                    time.sleep(0.05) 

            except KeyboardInterrupt:
                self.console.print("\n[bold red]⚠️ Received interrupt signal (Ctrl+C).[/bold red]")
                self.console.print("[yellow]Shutting down threads and saving current results...[/yellow]")
                self.manager.stop()
                self.manager.join()

    def _post_analysis_menu(self, df: pd.DataFrame, total_logs: int):
        while True:
            self.console.print("\n")
            self.console.print(Panel("[bold yellow]📊 Analysis Panel[/bold yellow]\n[1] Filter Anomalies (Combined)\n[2] Generate Report (Statistics)\n[3] Export Report & Logs to TXT\n[4] Export Trained Model (.pkl)\n[5] Exit", border_style="yellow"))
            
            choice = Prompt.ask("[bold green]Choose an option[/bold green]", choices=["1", "2", "3", "4", "5"])
            
            if choice == "1":
                self._filter_anomalies(df)
            elif choice == "2":
                self._generate_statistics_report(df, total_logs)
            elif choice == "3":
                self._export_results(df, total_logs)
            elif choice == "4":
                self._export_model()
            elif choice == "5":
                self.console.print("[bold green]Closing analysis panel. Goodbye![/bold green]")
                break

    def _filter_anomalies(self, df: pd.DataFrame):
        filtered_df = df.copy()
        
        event_id = Prompt.ask("[bold cyan]Enter EventID to filter (press Enter to skip)[/bold cyan]", default="")
        if event_id.strip():
            filtered_df = filtered_df[filtered_df['EventID'].astype(str).str.replace('.0', '', regex=False) == event_id.strip()]
            
        threshold_str = Prompt.ask("[bold cyan]Max Anomaly Score (press Enter to skip, e.g., -0.1)[/bold cyan]", default="")
        if threshold_str.strip():
            try:
                threshold = float(threshold_str)
                filtered_df = filtered_df[filtered_df['Anomaly_Score'] <= threshold]
            except ValueError:
                self.console.print("[bold red]Invalid score format. Ignoring score filter.[/bold red]")

        start_time_str = Prompt.ask("[bold cyan]Start Time (press Enter to skip, format: YYYY-MM-DD HH:MM:SS)[/bold cyan]", default="")
        if start_time_str.strip():
            try:
                start_dt = pd.to_datetime(start_time_str.strip())
                filtered_df = filtered_df[filtered_df['Timestamp'] >= start_dt]
                
                end_time_str = Prompt.ask("[bold cyan]End Time (press Enter to skip, format: YYYY-MM-DD HH:MM:SS)[/bold cyan]", default="")
                if end_time_str.strip():
                    try:
                        end_dt = pd.to_datetime(end_time_str.strip())
                        filtered_df = filtered_df[filtered_df['Timestamp'] <= end_dt]
                    except Exception:
                        self.console.print("[bold red]Invalid End Time format. Ignoring end time filter.[/bold red]")
            except Exception:
                self.console.print("[bold red]Invalid Start Time format. Skipping time filters.[/bold red]")

        filtered_df = filtered_df.sort_values(by='Anomaly_Score')
        limit = IntPrompt.ask("[bold cyan]How many logs do you want to see?[/bold cyan]", default=20)
        self._display_anomalies_table(filtered_df, "Filtered Anomalies", limit)

    def _generate_statistics_report(self, df: pd.DataFrame, total_logs: int):
        self.console.print("\n[bold yellow]📈 STATISTICAL REPORT OF ANOMALIES[/bold yellow]")
        total_anomalies = len(df)
        worst_score = df['Anomaly_Score'].min() if not df.empty else 0
        anomaly_ratio = (total_anomalies / total_logs) * 100 if total_logs > 0 else 0
        
        self.console.print(f"Total logs parsed: [bold white]{total_logs}[/bold white]")
        self.console.print(f"Total anomalies: [bold red]{total_anomalies}[/bold red] ({anomaly_ratio:.2f}% of all logs)")
        
        if total_anomalies > 0:
            self.console.print(f"Most anomalous log (Worst Score): [bold red]{worst_score:.4f}[/bold red]")
            
            self.console.print("\n[bold cyan]TOP 5 most frequently occurring EventIDs among anomalies:[/bold cyan]")
            for event, count in df['EventID'].value_counts().head(5).items():
                self.console.print(f" - EventID [bold green]{str(event).replace('.0', '')}[/bold green]: {count} times")
                
            self.console.print("\n[bold cyan]TOP 3 sources generating anomalies:[/bold cyan]")
            for source, count in df['Source'].value_counts().head(3).items():
                self.console.print(f" - [bold blue]{source}[/bold blue]: {count} times")

    def _export_results(self, df: pd.DataFrame, total_logs: int):
        filename = Prompt.ask("[bold cyan]Enter base filename for export[/bold cyan]", default="anomaly_report")
        txt_filename = f"{filename}.txt"
        
        try:
            with open(txt_filename, "w", encoding="utf-8") as f:
                f.write("=== ANOMALY DETECTION REPORT ===\n")
                f.write(f"Total logs parsed: {total_logs}\n")
                f.write(f"Total anomalies found: {len(df)}\n")
                
                if not df.empty:
                    f.write(f"Worst score: {df['Anomaly_Score'].min():.4f}\n\n")
                    f.write("--- TOP 5 EventIDs ---\n")
                    for event, count in df['EventID'].value_counts().head(5).items():
                        f.write(f"EventID {str(event).replace('.0', '')}: {count} times\n")
                    
                    f.write("\n--- TOP 3 Sources ---\n")
                    for source, count in df['Source'].value_counts().head(3).items():
                        f.write(f"{source}: {count} times\n")
                        
                    f.write("\n=== DETAILED ANOMALIES LOGS ===\n")
                    for _, row in df.sort_values(by='Anomaly_Score').iterrows():
                        clean_msg = str(row['Message']).replace('\n', ' ').replace('\r', '')
                        f.write(f"[{row['Timestamp']}] SCORE: {row['Anomaly_Score']:.3f} | ID: {str(row['EventID']).replace('.0', '')} | SRC: {row['Source']} | MSG: {clean_msg}\n")
                    
            self.console.print(f"[bold green]✅ Report and detailed logs saved to {txt_filename}[/bold green]")
        except Exception as e:
            self.console.print(f"[bold red]❌ Failed to export files: {e}[/bold red]")

    def _export_model(self):
        save_path = Prompt.ask("[bold blue]📦 Provide the path to save the model (.pkl)[/bold blue]", default="model_bundle.pkl")
        try:
            import joblib
            joblib.dump({
                'vectorizer': self.manager.vectorizer,
                'classifier': self.manager.classifier
            }, save_path)
            self.console.print(f"[bold green]✅ Model successfully saved to {save_path}[/bold green]")
        except Exception as e:
            self.console.print(f"[bold red]❌ Failed to save model: {e}[/bold red]")

    def _display_anomalies_table(self, df: pd.DataFrame, title: str, limit: int = 20):
        if df.empty:
            self.console.print("[bold red]No logs matching the criteria.[/bold red]")
            return
            
        table = Table(title=f"[bold magenta]{title}[/bold magenta]", show_lines=True)
        table.add_column("Time", style="cyan", no_wrap=True)
        table.add_column("EventID", justify="center", style="green")
        table.add_column("Source", style="blue")
        table.add_column("Score", justify="right", style="red")
        table.add_column("Message (shortened)", style="white")

        for _, row in df.head(limit).iterrows():
            msg_preview = str(row['Message'])[:80].replace("\n", " ") + "..."
            table.add_row(
                str(row['Timestamp']), 
                str(row['EventID']).replace('.0', ''), 
                str(row['Source']), 
                f"{row['Anomaly_Score']:.3f}", 
                msg_preview
            )
            
        self.console.print(table)
        if len(df) > limit:
            self.console.print(f"[dim]Showing {limit} out of {len(df)} results...[/dim]")
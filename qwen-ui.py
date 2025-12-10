import os
import json
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import threading
import shutil
import customtkinter as ctk

# Configuração global do CustomTkinter
ctk.set_appearance_mode("Dark")  # Modes: "System" (standard), "Dark", "Light"
ctk.set_default_color_theme("blue")  # Themes: "blue" (standard), "green", "dark-blue"

def rle_to_mask(rle, height, width):
    """Decodifica RLE (Run-Length Encoding) para máscara binária."""
    mask = np.zeros(height * width, dtype=np.uint8)
    for i in range(0, len(rle), 2):
        start = rle[i]
        length = rle[i + 1]
        mask[start:start + length] = 1
    return mask.reshape((height, width), order='C')

def mask_to_yolo_poly_coords(mask):
    """Converte máscara binária para polígonos normalizados (YOLO)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return []
    cnt = max(contours, key=cv2.contourArea)
    cnt = cnt.squeeze()
    if cnt.ndim == 1:
        return []
    h, w = mask.shape
    norm_coords = []
    for point in cnt:
        x_norm = float(point[0]) / w
        y_norm = float(point[1]) / h
        norm_coords.extend([x_norm, y_norm])
    return norm_coords

class SAMInterface(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        self.title("Filtragem de mascaras SAM")
        self.geometry("1400x800")
        
        # Variáveis de dados
        self.image_dir = None
        self.images = []
        self.current_image_path = None
        self.current_image = None
        self.current_pil_image = None
        self.classes = []
        self.sam_result = None
        self.mask_assignments = {}
        self.poly_to_mask_index = {}
        self.image_buttons = {} # Para rastrear botões da lista
        self.selected_image_btn = None
        
        self.setup_ui()
        
    def setup_ui(self):
        # --- Layout Principal ---
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        # --- Sidebar (Esquerda) ---
        self.sidebar = ctk.CTkFrame(self, width=300, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_rowconfigure(4, weight=1) # Listbox expande
        
        # Título
        self.logo_label = ctk.CTkLabel(self.sidebar, text="Opções", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))
        
        # Botão Selecionar Diretório
        self.btn_dir = ctk.CTkButton(self.sidebar, text="Abrir Pasta de Imagens", command=self.select_directory)
        self.btn_dir.grid(row=1, column=0, padx=20, pady=10)
        
        # Área de Classes
        self.frame_classes = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        self.frame_classes.grid(row=2, column=0, padx=20, pady=10, sticky="ew")
        
        ctk.CTkLabel(self.frame_classes, text="Classes (uma por linha):", anchor="w").pack(fill="x")
        self.txt_classes = ctk.CTkTextbox(self.frame_classes, height=100)
        self.txt_classes.pack(fill="x", pady=5)
        
        self.btn_set_classes = ctk.CTkButton(self.frame_classes, text="Definir Classes", command=self.set_classes, fg_color="transparent", border_width=2, text_color=("gray10", "#DCE4EE"))
        self.btn_set_classes.pack(fill="x", pady=5)
        
        self.lbl_class_status = ctk.CTkLabel(self.frame_classes, text="Nenhuma classe definida", text_color="gray", font=ctk.CTkFont(size=12))
        self.lbl_class_status.pack(fill="x")

        # Lista de Imagens (Scrollable Frame substituindo Listbox)
        ctk.CTkLabel(self.sidebar, text="Imagens:", anchor="w").grid(row=3, column=0, padx=20, pady=(10, 0), sticky="w")
        
        self.scroll_images = ctk.CTkScrollableFrame(self.sidebar, label_text="")
        self.scroll_images.grid(row=4, column=0, padx=20, pady=10, sticky="nsew")
        
        # Botão Salvar
        self.btn_save = ctk.CTkButton(self.sidebar, text="Salvar Anotações (YOLO)", command=self.save_annotations, fg_color="#2CC985", hover_color="#22A06B")
        self.btn_save.grid(row=5, column=0, padx=20, pady=20, sticky="ew")

        # --- Área Principal (Direita) ---
        self.main_area = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        self.main_area.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        self.main_area.grid_rowconfigure(0, weight=1)
        self.main_area.grid_columnconfigure(0, weight=1)
        
        # Canvas Wrapper (para centralizar e borda)
        self.canvas_frame = ctk.CTkFrame(self.main_area, fg_color="#101010") # Fundo escuro para imagem
        self.canvas_frame.grid(row=0, column=0, sticky="nsew")
        
        # Canvas Nativo do Tkinter (Melhor performance para desenho de polígonos)
        self.canvas = tk.Canvas(self.canvas_frame, bg="#101010", highlightthickness=0, cursor="cross")
        self.canvas.pack(fill="both", expand=True, padx=5, pady=5)
        
        # Overlay de Loading (Label flutuante)
        self.loading_label = ctk.CTkLabel(self.canvas_frame, text="Processando...", width=200, height=50, corner_radius=10, fg_color="gray20", font=ctk.CTkFont(size=16))
        
    def select_directory(self):
        directory = filedialog.askdirectory(title="Selecione o diretório de imagens")
        if not directory:
            return
        
        self.image_dir = directory
        self.images = []
        
        # Limpar lista atual
        for widget in self.scroll_images.winfo_children():
            widget.destroy()
        self.image_buttons = {}
        self.selected_image_btn = None
        
        valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp')
        files = sorted(os.listdir(directory))
        
        count = 0
        for filename in files:
            if filename.lower().endswith(valid_extensions):
                txt_file = os.path.join(directory, os.path.splitext(filename)[0] + '.txt')
                if os.path.exists(txt_file):
                    self.images.append(filename)
                    # Criar botão para cada imagem
                    btn = ctk.CTkButton(
                        self.scroll_images, 
                        text=filename, 
                        anchor="w", 
                        fg_color="transparent", 
                        text_color=("gray10", "#DCE4EE"),
                        command=lambda f=filename: self.on_image_select(f)
                    )
                    btn.pack(fill="x", pady=2)
                    self.image_buttons[filename] = btn
                    count += 1
        
        if count > 0:
            messagebox.showinfo("Sucesso", f"{count} imagens com máscaras carregadas!")
        else:
            messagebox.showwarning("Aviso", "Nenhuma imagem com arquivo .txt correspondente encontrada.")

    def set_classes(self):
        content = self.txt_classes.get("1.0", "end").strip()
        if not content:
            messagebox.showwarning("Aviso", "Digite pelo menos uma classe!")
            return
            
        self.classes = [line.strip() for line in content.split('\n') if line.strip()]
        self.lbl_class_status.configure(text=f"{len(self.classes)} classes definidas", text_color="#2CC985")
        messagebox.showinfo("Sucesso", "Classes atualizadas com sucesso!")

    def show_loading(self, show=True):
        if show:
            self.loading_label.place(relx=0.5, rely=0.5, anchor="center")
            self.update_idletasks()
        else:
            self.loading_label.place_forget()

    def on_image_select(self, filename):
        # Atualizar visual da seleção na lista
        if self.selected_image_btn:
            self.selected_image_btn.configure(fg_color="transparent")
        
        if filename in self.image_buttons:
            self.selected_image_btn = self.image_buttons[filename]
            self.selected_image_btn.configure(fg_color=("gray75", "gray25"))
            
        self.current_image_path = os.path.join(self.image_dir, filename)
        
        # Limpar dados
        self.sam_result = None
        self.mask_assignments = {}
        self.poly_to_mask_index = {}
        self.canvas.delete("all")
        
        # Thread para não travar UI
        threading.Thread(target=self.load_image_data).start()

    def load_image_data(self):
        self.show_loading(True)
        try:
            # Carregar Imagem
            self.current_image = cv2.imread(self.current_image_path)
            self.current_pil_image = Image.open(self.current_image_path)
            
            # Carregar Máscaras
            basename = os.path.splitext(os.path.basename(self.current_image_path))[0]
            mask_path = os.path.join(self.image_dir, basename + '.txt')
            
            img_h, img_w = self.current_image.shape[:2]
            self.sam_result = []
            
            if os.path.exists(mask_path):
                with open(mask_path, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('Nenhuma'):
                            try:
                                rle = json.loads(line)
                                mask = rle_to_mask(rle, img_h, img_w)
                                area = np.sum(mask)
                                self.sam_result.append({
                                    'segmentation': mask.astype(bool),
                                    'area': int(area)
                                })
                            except:
                                pass
            
            # Agendar atualização da UI na thread principal
            self.after(0, self.finish_loading)
            
        except Exception as e:
            print(f"Erro: {e}")
            self.after(0, lambda: self.show_loading(False))

    def finish_loading(self):
        self.show_loading(False)
        self.display_image()
        if self.sam_result:
            self.display_segmentation()

    def display_image(self):
        if self.current_pil_image is None:
            return
            
        # Redimensionar mantendo aspecto
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 10 or ch < 10: return
        
        img_w, img_h = self.current_pil_image.size
        ratio = min(cw/img_w, ch/img_h)
        new_w = int(img_w * ratio)
        new_h = int(img_h * ratio)
        
        self.resized_image = self.current_pil_image.resize((new_w, new_h), Image.Resampling.LANCZOS)
        self.tk_image = ImageTk.PhotoImage(self.resized_image)
        
        self.canvas.delete("all")
        # Centralizar
        x_center = cw // 2
        y_center = ch // 2
        self.canvas.create_image(x_center, y_center, anchor="center", image=self.tk_image)
        
        # Guardar dados de escala para conversão de coordenadas
        self.display_scale = ratio
        self.display_offset_x = x_center - (new_w // 2)
        self.display_offset_y = y_center - (new_h // 2)

    def display_segmentation(self):
        if not self.sam_result: return
        
        for i, mask_info in enumerate(self.sam_result):
            mask = mask_info['segmentation'].astype(np.uint8) * 255
            
            # Redimensionar máscara para o tamanho exibido
            disp_w, disp_h = self.resized_image.size
            mask_resized = cv2.resize(mask, (disp_w, disp_h))
            
            contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours: continue
            
            cnt = max(contours, key=cv2.contourArea)
            
            # Ajustar coordenadas com offset
            points = []
            for pt in cnt:
                x = pt[0][0] + self.display_offset_x
                y = pt[0][1] + self.display_offset_y
                points.extend([x, y])
            
            # Cor
            if i in self.mask_assignments:
                color = "#00FF00" # Verde para confirmado
                stipple = None
                width = 3
            else:
                # Cor aleatória consistente baseada no índice
                color = "#%06x" % ((0x123456 + i * 100000) & 0xFFFFFF)
                stipple = "gray50"
                width = 2
                
            poly_id = self.canvas.create_polygon(
                points, 
                outline=color, 
                fill=color, 
                stipple=stipple, 
                width=width,
                tags=f"mask_{i}"
            )
            
            self.canvas.tag_bind(poly_id, "<Button-1>", lambda e, idx=i: self.on_mask_click_event(e, idx))

    def on_mask_click_event(self, event, clicked_idx):
        if not self.classes:
            messagebox.showwarning("Aviso", "Defina as classes primeiro!")
            return

        # Coordenadas no canvas
        cx = self.canvas.canvasx(event.x)
        cy = self.canvas.canvasy(event.y)
        
        # Converter para imagem original
        ox = int((cx - self.display_offset_x) / self.display_scale)
        oy = int((cy - self.display_offset_y) / self.display_scale)
        
        # Checar sobreposição na imagem original
        candidates = []
        h, w = self.current_image.shape[:2]
        
        if 0 <= ox < w and 0 <= oy < h:
            for i, item in enumerate(self.sam_result):
                mask = item['segmentation']
                if mask[oy, ox]:
                    candidates.append((i, item['area']))
        
        if len(candidates) > 1:
            self.show_overlap_modal(candidates)
        elif len(candidates) == 1:
            self.open_class_selector(candidates[0][0])
        else:
            self.open_class_selector(clicked_idx) # Fallback

    def show_overlap_modal(self, candidates):
        candidates.sort(key=lambda x: x[1]) # Menor área primeiro
        print(f"[DEBUG] Mostrando modal para {len(candidates)} candidatos")
        
        modal = ctk.CTkToplevel(self)
        modal.title("Seleção de Máscara")
        modal.geometry("900x400")
        modal.transient(self)
        # Centralizar modal
        modal.update_idletasks()
        x = self.winfo_x() + (self.winfo_width() // 2) - 450
        y = self.winfo_y() + (self.winfo_height() // 2) - 200
        modal.geometry(f"+{x}+{y}")
        modal.grab_set()
        
        ctk.CTkLabel(modal, text="Múltiplas máscaras detectadas. Clique na correta:", font=("Arial", 16, "bold")).pack(pady=15)
        
        # Frame principal de rolagem
        scroll = ctk.CTkScrollableFrame(modal, orientation="horizontal", height=250)
        scroll.pack(fill="both", expand=True, padx=20, pady=10)
        
        self.modal_selection = None
        self._preview_images = [] # Manter referência forte para evitar GC
        
        preview_size = 200
        img_rgb = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
        h_img, w_img = img_rgb.shape[:2]
        
        for i, (idx, area) in enumerate(candidates):
            # Container para cada opção
            frame = ctk.CTkFrame(scroll, fg_color="transparent")
            frame.pack(side="left", padx=15, pady=5)
            
            # Preparar a máscara e o recorte
            mask = self.sam_result[idx]['segmentation']
            
            # Criar overlay verde
            colored = img_rgb.copy()
            colored[mask] = (0, 255, 0)
            blended = cv2.addWeighted(img_rgb, 0.5, colored, 0.5, 0)
            
            # Recortar em volta da máscara (Bounding Box)
            y_indices, x_indices = np.where(mask)
            if len(y_indices) > 0:
                y_min, y_max = y_indices.min(), y_indices.max()
                x_min, x_max = x_indices.min(), x_indices.max()
                
                # Adicionar margem (padding)
                pad = 30
                y_min = max(0, y_min - pad)
                y_max = min(h_img, y_max + pad)
                x_min = max(0, x_min - pad)
                x_max = min(w_img, x_max + pad)
                
                crop = blended[y_min:y_max, x_min:x_max]
            else:
                crop = blended
            
            # Redimensionar para o tamanho do botão, mantendo aspecto
            ch, cw = crop.shape[:2]
            if ch > 0 and cw > 0:
                scale = min(preview_size/ch, preview_size/cw)
                nh, nw = int(ch * scale), int(cw * scale)
                crop_res = cv2.resize(crop, (nw, nh))
                
                pil_img = Image.fromarray(crop_res)
                tk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(nw, nh))
                self._preview_images.append(tk_img) # Guardar referência
                
                # Botão com a imagem
                btn_img = ctk.CTkButton(
                    frame, 
                    image=tk_img, 
                    text="", 
                    width=preview_size, 
                    height=preview_size,
                    fg_color="#2B2B2B",
                    hover_color="#3A3A3A",
                    border_width=2,
                    border_color="#444",
                    command=lambda ix=idx, m=modal: self.confirm_overlap_choice(ix, m)
                )
                btn_img.pack()
                
                # Label com info
                ctk.CTkLabel(frame, text=f"Máscara #{i+1}\nÁrea: {area}px", font=("Arial", 12)).pack(pady=5)
            else:
                print(f"[AVISO] Máscara {idx} vazia ou inválida.")

    def confirm_overlap_choice(self, idx, modal):
        modal.destroy()
        self.open_class_selector(idx)

    def open_class_selector(self, mask_idx):
        dialog = ctk.CTkToplevel(self)
        dialog.title("Classificar Objeto")
        dialog.geometry("300x200")
        dialog.transient(self)
        dialog.resizable(False, False)
        
        # Centralizar na tela
        dialog.update_idletasks()
        x = self.winfo_x() + (self.winfo_width() // 2) - 150
        y = self.winfo_y() + (self.winfo_height() // 2) - 100
        dialog.geometry(f"+{x}+{y}")
        
        ctk.CTkLabel(dialog, text=f"Selecione a classe para Máscara #{mask_idx}:").pack(pady=10)
        
        combo = ctk.CTkComboBox(dialog, values=self.classes)
        combo.pack(pady=10)
        combo.set(self.classes[0])
        
        # Se já tiver classe, pré-selecionar
        if mask_idx in self.mask_assignments:
            cls_id = self.mask_assignments[mask_idx]
            if 0 <= cls_id < len(self.classes):
                combo.set(self.classes[cls_id])
        
        def confirm():
            choice = combo.get()
            if choice in self.classes:
                cls_id = self.classes.index(choice)
                self.mask_assignments[mask_idx] = cls_id
                self.display_segmentation() # Redesenhar para atualizar cor
                dialog.destroy()
        
        ctk.CTkButton(dialog, text="Confirmar", command=confirm, fg_color="#2CC985").pack(pady=10)
        dialog.grab_set() # Modal

    def save_annotations(self):
        if not self.current_image_path or not self.mask_assignments:
            messagebox.showwarning("Aviso", "Nada para salvar ou nenhuma imagem aberta.")
            return
            
        result_dir = os.path.join(self.image_dir, "result")
        os.makedirs(os.path.join(result_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(result_dir, "labels"), exist_ok=True)
        
        # Salvar classes
        with open(os.path.join(result_dir, "classes.txt"), 'w') as f:
            f.write('\n'.join(self.classes))
            
        # Copiar imagem
        img_name = os.path.basename(self.current_image_path)
        shutil.copy(self.current_image_path, os.path.join(result_dir, "images", img_name))
        
        # Criar Label
        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = os.path.join(result_dir, "labels", label_name)
        
        with open(label_path, 'w') as f:
            for mask_idx, cls_id in self.mask_assignments.items():
                mask = self.sam_result[mask_idx]['segmentation']
                coords = mask_to_yolo_poly_coords(mask)
                if coords:
                    line = f"{cls_id} " + " ".join(f"{c:.6f}" for c in coords)
                    f.write(line + "\n")
                    
        messagebox.showinfo("Sucesso", f"Salvo em: {label_path}")

if __name__ == "__main__":
    app = SAMInterface()
    app.mainloop()

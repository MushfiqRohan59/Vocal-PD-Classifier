// src/components/modals/InsightModal.jsx
import React from 'react';
import { X, AlertCircle } from 'lucide-react';

export default function InsightModal({ isOpen, onClose, title, imageUrl }) {
  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/60 backdrop-blur-sm">
      <div className="relative w-full max-w-4xl bg-white rounded-xl shadow-2xl overflow-hidden animate-in fade-in zoom-in duration-200">
        
        {/* Header */}
        <div className="flex items-center justify-between p-4 border-b border-slate-100">
          <h3 className="text-lg font-bold text-slate-800">{title}</h3>
          <button 
            onClick={onClose}
            className="p-1 hover:bg-slate-100 rounded-full transition-colors"
          >
            <X className="w-6 h-6 text-slate-400" />
          </button>
        </div>

        {/* Content */}
        <div className="p-6 bg-slate-50 flex items-center justify-center min-h-[400px]">
          {imageUrl ? (
            <img 
              src={imageUrl} 
              alt={title}
              className="max-w-full max-h-[70vh] rounded-lg shadow-sm border border-slate-200 object-contain"
              onError={(e) => {
                e.target.style.display = 'none';
                e.target.nextSibling.style.display = 'flex';
              }}
            />
          ) : null}
          
          {/* Fallback Error State */}
          <div className="hidden flex-col items-center gap-3 text-slate-500">
            <AlertCircle className="w-12 h-12 text-slate-300" />
            <p className="font-medium text-center">
              Artifact not found.<br/>
              <span className="text-sm font-normal">Ensure the model training has completed for this pipeline.</span>
            </p>
          </div>
        </div>

        {/* Footer */}
        <div className="p-4 border-t border-slate-100 bg-white text-right">
          <button 
            onClick={onClose}
            className="px-4 py-2 bg-slate-800 text-white rounded-lg text-sm font-medium hover:bg-slate-700 transition-colors"
          >
            Close Insight
          </button>
        </div>
      </div>
    </div>
  );
}